"""
Conformal Risk Control (CRC) 核心模块
实现基于保形风险控制的多标签缺陷检测决策逻辑

核心公式:
    E[ Σ_{k∈K_crit} w_k * I(ŷ_k=0, y*_k=1) ] ≤ α
    
其中:
    - K_crit: 致命缺陷索引集合
    - w_k: 缺陷k的漏检权重
    - ŷ_k: 模型对缺陷k的预测 (0或1)
    - y*_k: 缺陷k的真实标签
    - α: 风险预算

阈值策略: 拉格朗日对偶优化
    为每个致命类独立求解最优 λ_k，通过共享的拉格朗日乘子 μ
    在全局风险约束下协调各类阈值:

    max_{λ} Σ_k λ_k   s.t.  Σ_k w_k·FN_k(λ_k)/(n·W_max) ≤ α

    引入对偶变量 μ ≥ 0，各类独立子问题:
    λ_k*(μ) = argmax_{λ_k} [ λ_k - μ·w_k·FN_k(λ_k)/(n·W_max) ]

    二分搜索 μ* 使约束恰好取等。
    权重大的类自动获得更低阈值（更保守），这是KKT条件的自然结果。
"""

import numpy as np
import torch
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass, field


@dataclass
class CRCResult:
    """CRC校准结果"""
    optimal_lambda: float  # 全局λ (global策略) 或代表性λ (lagrangian策略)
    empirical_risk: float
    risk_budget: float
    calibration_size: int
    threshold_strategy: str = 'global'
    # 类别特定阈值: {class_index: threshold}
    per_class_lambdas: Optional[Dict[int, float]] = None
    # 各类别风险贡献: {class_index: risk_k}
    per_class_risks: Optional[Dict[int, float]] = None
    # 拉格朗日对偶变量 μ* (lagrangian策略)
    optimal_mu: Optional[float] = None
    # 有限样本校正信息
    use_finite_sample_correction: bool = True
    finite_sample_correction: float = 0.0
    adjusted_alpha: Optional[float] = None
    lambda_search_history: Optional[List[Tuple[float, float]]] = None


class ConformalRiskController:
    """
    Conformal Risk Control 控制器
    
    支持两种阈值策略:
    
    1. global (全局阈值):
       ŷ_k = 1  if  p_k ≥ λ
       单一阈值λ，所有类别共用
    
    2. lagrangian (拉格朗日对偶优化):
       在满足全局风险约束下，最大化各阈值之和（减少误报/过检）:
       
       max_{λ} Σ_k λ_k
       s.t.  Σ_{k∈K_crit} w_k·FN_k(λ_k) / (n·W_max) ≤ α
       
       利用风险可分离性，引入拉格朗日乘子 μ ≥ 0:
       L = Σ_k λ_k - μ·(Σ_k w_k·FN_k(λ_k)/(n·W_max) - α)
       
       各类独立求解:  λ_k*(μ) = argmax [ λ_k - μ·w_k·FN_k(λ_k)/(n·W_max) ]
       二分搜索 μ* 使全局约束紧绑定。
       
       权重大的类 → 每个FN的拉格朗日惩罚更高 → 自动获得更低阈值
       这是KKT条件的自然结果，无需人为设定缩放规则。
    """
    
    def __init__(
        self,
        num_classes: int,
        critical_indices: List[int],
        weights: Dict[int, float],
        alpha: float = 0.01,
        lambda_min: float = 0.0,
        lambda_max: float = 1.0,
        lambda_step: float = 0.001,
        threshold_strategy: str = 'global',
        use_finite_sample_correction: bool = True,
    ):
        """
        初始化CRC控制器
        
        Args:
            num_classes: 缺陷类别总数
            critical_indices: 致命缺陷的索引列表 K_crit
            weights: 各缺陷的权重字典 {index: weight}
            alpha: 风险预算
            lambda_min: λ搜索下界
            lambda_max: λ搜索上界
            lambda_step: λ搜索步长
            threshold_strategy: 阈值策略 ('global', 'lagrangian')
            use_finite_sample_correction: 是否启用有限样本校正
        """
        self.num_classes = num_classes
        self.critical_indices = critical_indices
        self.weights = weights
        self.alpha = alpha
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.lambda_step = lambda_step
        self.threshold_strategy = threshold_strategy
        self.use_finite_sample_correction = use_finite_sample_correction
        
        # 校准后的阈值
        self.optimal_lambda: Optional[float] = None  # 全局λ 或代表性λ
        self.per_class_lambdas: Optional[Dict[int, float]] = None  # 类别特定阈值
        self.calibration_result: Optional[CRCResult] = None
        
        # 构建权重向量和掩码
        self._weight_vector = np.zeros(num_classes)
        self._critical_mask = np.zeros(num_classes, dtype=bool)
        for idx in range(num_classes):
            self._weight_vector[idx] = weights.get(idx, 0.0)
        for idx in critical_indices:
            self._critical_mask[idx] = True
        
        # W_max = Σ_{k∈K_crit} w_k
        self._W_max = self._weight_vector[self.critical_indices].sum()
        if self._W_max == 0:
            self._W_max = 1.0
    
    def compute_weighted_fnr(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        threshold  # float or np.ndarray
    ) -> float:
        """
        计算归一化的加权假阴性风险（漏检风险）
        
        风险定义（归一化后）:
            R(λ) = (1/n) * Σ_i [ Σ_{k∈K_crit} w_k * I(ŷ_{i,k}=0, y_{i,k}=1) ] / W_max
        
        支持标量阈值（全局）和向量阈值（类别特定）
        
        Args:
            probs: 预测概率 shape (n_samples, n_classes)
            labels: 真实标签 shape (n_samples, n_classes)
            threshold: 决策阈值，标量float或向量np.ndarray shape (n_classes,)
        
        Returns:
            归一化的平均加权漏检风险 ∈ [0, 1]
        """
        n_samples = probs.shape[0]
        
        # 支持向量阈值: threshold可以是标量或(n_classes,)向量
        if isinstance(threshold, np.ndarray):
            preds = (probs >= threshold[np.newaxis, :]).astype(float)
        else:
            preds = (probs >= threshold).astype(float)
        
        # 计算漏检: 真实为1但预测为0
        false_negatives = (labels == 1) & (preds == 0)
        
        # 只考虑致命缺陷
        fn_critical = false_negatives[:, self.critical_indices]
        weights_critical = self._weight_vector[self.critical_indices]
        
        # 加权漏检数
        weighted_fn = fn_critical * weights_critical[np.newaxis, :]
        
        # 归一化的平均风险: 除以 n_samples 和 W_max
        risk = weighted_fn.sum() / (n_samples * self._W_max)
        
        return risk
    
    def compute_per_class_risks(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        threshold  # float or np.ndarray
    ) -> Dict[int, float]:
        """
        计算各致命类别的风险贡献
        
        R_k(λ_k) = w_k/W_max · (1/n) Σ_i I(p_{i,k} < λ_k, y_{i,k}=1)
        
        Args:
            probs: 预测概率 shape (n_samples, n_classes)
            labels: 真实标签 shape (n_samples, n_classes)
            threshold: 标量或向量阈值
        
        Returns:
            {class_index: risk_contribution}
        """
        n_samples = probs.shape[0]
        
        if isinstance(threshold, np.ndarray):
            preds = (probs >= threshold[np.newaxis, :]).astype(float)
        else:
            preds = (probs >= threshold).astype(float)
        
        false_negatives = (labels == 1) & (preds == 0)
        per_class_risks = {}
        
        for k in self.critical_indices:
            fn_k = false_negatives[:, k].sum()
            w_k = self._weight_vector[k]
            risk_k = w_k * fn_k / (n_samples * self._W_max)
            per_class_risks[k] = risk_k
        
        return per_class_risks
    
    def compute_sample_risks(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        threshold  # float or np.ndarray
    ) -> np.ndarray:
        """
        计算每个样本的归一化加权漏检风险
        
        Args:
            probs: 预测概率 shape (n_samples, n_classes)
            labels: 真实标签 shape (n_samples, n_classes)
            threshold: 决策阈值，标量或向量
        
        Returns:
            每个样本的归一化风险值 shape (n_samples,)，值域 [0, 1]
        """
        if isinstance(threshold, np.ndarray):
            preds = (probs >= threshold[np.newaxis, :]).astype(float)
        else:
            preds = (probs >= threshold).astype(float)
        false_negatives = (labels == 1) & (preds == 0)
        fn_critical = false_negatives[:, self.critical_indices]
        weights_critical = self._weight_vector[self.critical_indices]
        sample_risks = (fn_critical * weights_critical[np.newaxis, :]).sum(axis=1) / self._W_max
        return sample_risks
    
    def calibrate(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        return_history: bool = False
    ) -> CRCResult:
        """
        在校准集上执行拉格朗日对偶优化，搜索各类最优阈值向量 λ*

        Args:
            probs: 校准集预测概率 shape (n_samples, n_classes)
            labels: 校准集真实标签 shape (n_samples, n_classes)
            return_history: 是否返回搜索历史

        Returns:
            CRCResult
        """
        return self._calibrate_lagrangian(probs, labels, return_history)
    
    def _compute_finite_sample_correction(self, n_samples: int) -> float:
        """
        计算有限样本校正项（CLT近似）

        原始 Hoeffding 校正: sqrt(log(1/delta) / (2n))
        对于小 alpha（如0.005）过于保守，校正项可能超过 alpha 本身，
        导致 adjusted_alpha 被截断为 0，强制零漏检，阈值极端化。

        改用 CLT 校正（更紧的上界）:
            correction = z_{1-delta} * sqrt(alpha * (1 - alpha) / n)

        该公式来自正态近似的单侧置信区间，适用于 n 较大、alpha 较小的场景，
        校正项约为 Hoeffding 的 1/10，不会吃尽 alpha 预算。
        """
        delta = 0.05
        z = 1.6449  # norm.ppf(1 - 0.05), 即 z_{0.95}
        alpha = self.alpha
        return z * np.sqrt(alpha * (1.0 - alpha) / n_samples)
    
    def _solve_class_subproblem(
        self,
        mu: float,
        positive_probs_k: np.ndarray,
        w_k: float,
        n_samples: int
    ) -> Tuple[float, int]:
        """
        求解类别k的拉格朗日子问题
        
        给定μ，求解:
            λ_k*(μ) = argmax_{λ_k} [ λ_k - μ·w_k·FN_k(λ_k) / (n·W_max) ]
        
        FN_k(λ_k) 是阶梯函数: 正样本概率排序后，
        在区间 [c_{j}, c_{j+1}) 内 FN_k = j（有j个正样本被漏检）。
        
        在每个阶梯段内目标函数关于λ_k线性递增，因此最优值一定在
        某个断点 c_j 处取得（即某个段的右端点）。
        
        遍历所有断点（从高到低 = 从FN少到多），在每个断点处计算
        目标值，取最大者。
        
        Args:
            mu: 拉格朗日乘子
            positive_probs_k: 类别k所有正样本的预测概率 (已排序或未排序均可)
            w_k: 类别k的权重
            n_samples: 校准集总样本数
        
        Returns:
            (optimal_lambda_k, fn_count_k) 最优阈值和对应的漏检数
        """
        penalty_per_fn = mu * w_k / (n_samples * self._W_max)
        
        m_k = len(positive_probs_k)
        if m_k == 0:
            # 没有正样本，FN恒为0，λ_k尽可能大
            return self.lambda_max, 0
        
        # 排序正样本概率 (升序)
        sorted_probs = np.sort(positive_probs_k)
        
        # 考虑的候选断点:
        # - λ_k = lambda_max (所有正样本在λ上方时 FN可能为0的区域)
        # - λ_k = 每个正样本概率 c_j (断点处)
        # - λ_k = lambda_min (FN = m_k, 全部漏检)
        #
        # 在 λ_k = c_j 处 (c_j 是第j个最小的正样本概率, 0-indexed):
        #   FN_k = j  (有j个正样本概率 < c_j, 即 c_0, ..., c_{j-1})
        #   注意: p_{i,k} >= λ_k 判定为正, 所以 λ_k = c_j 时 c_j 本身不漏检
        #
        # 在 λ_k > max(sorted_probs) 时: FN_k = m_k (全漏)
        # 在 λ_k <= min(sorted_probs) 时: FN_k = 0 (全检出)
        
        best_obj = -np.inf
        best_lambda = self.lambda_min
        best_fn = m_k
        
        # 候选1: λ_k = lambda_min → FN = 0
        obj = self.lambda_min - penalty_per_fn * 0
        if obj > best_obj:
            best_obj = obj
            best_lambda = self.lambda_min
            best_fn = 0
        
        # 候选2: 每个断点 c_j (j=0,...,m_k-1)
        # 在 λ_k = c_j 时:
        #   - c_j 及以上的正样本都被检出 (p >= λ → 预测为正)
        #   - c_0, ..., c_{j-1} 被漏检 (p < λ)
        #   - FN_k = j
        for j in range(m_k):
            lam_candidate = sorted_probs[j]
            fn_j = j  # j个正样本概率严格小于c_j会被漏检
            obj = lam_candidate - penalty_per_fn * fn_j
            if obj > best_obj:
                best_obj = obj
                best_lambda = lam_candidate
                best_fn = fn_j
        
        # 候选3: λ_k 刚好超过最大正样本概率 → FN = m_k
        # 这等价于 λ_k = max(sorted_probs) + epsilon, 但我们用 lambda_max
        lam_candidate = min(sorted_probs[-1] + self.lambda_step, self.lambda_max)
        obj = lam_candidate - penalty_per_fn * m_k
        if obj > best_obj:
            best_obj = obj
            best_lambda = lam_candidate
            best_fn = m_k
        
        return best_lambda, best_fn
    
    def _compute_risk_for_mu(
        self,
        mu: float,
        class_positive_probs: Dict[int, np.ndarray],
        n_samples: int
    ) -> Tuple[float, Dict[int, float], Dict[int, int]]:
        """
        给定μ，求解所有类的子问题并计算总风险
        
        Args:
            mu: 拉格朗日乘子
            class_positive_probs: {class_index: sorted_positive_probs}
            n_samples: 校准集总样本数
        
        Returns:
            (total_risk, per_class_lambdas, per_class_fns)
        """
        per_class_lambdas = {}
        per_class_fns = {}
        total_risk = 0.0
        
        for k in self.critical_indices:
            w_k = self._weight_vector[k]
            pos_probs = class_positive_probs.get(k, np.array([]))
            
            lam_k, fn_k = self._solve_class_subproblem(mu, pos_probs, w_k, n_samples)
            per_class_lambdas[k] = lam_k
            per_class_fns[k] = fn_k
            total_risk += w_k * fn_k / (n_samples * self._W_max)
        
        return total_risk, per_class_lambdas, per_class_fns
    
    def _calibrate_lagrangian(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        return_history: bool = False
    ) -> CRCResult:
        """
        拉格朗日对偶优化校准
        
        求解约束优化问题:
            max_{λ} Σ_k λ_k
            s.t.  Σ_{k∈K_crit} w_k·FN_k(λ_k) / (n·W_max) ≤ α
        
        通过拉格朗日对偶分解:
        1. 对每个致命类k，提取正样本概率作为断点序列
        2. 二分搜索对偶变量 μ (风险的"价格"):
           - 给定μ，各类独立求解子问题 λ_k*(μ)
           - μ大 → 惩罚FN更重 → 阈值更低 → 风险更低
           - μ小 → 惩罚FN更轻 → 阈值更高 → 风险更高
        3. 找到 μ* 使总风险恰好 ≤ α (Hoeffding校正后)
        
        权重差异化由优化问题的KKT条件自然推导:
        - 高w_k → penalty_per_fn = μ·w_k/(n·W_max) 更大 → λ_k更低(更保守)
        - 低w_k → penalty_per_fn更小 → λ_k更高(更宽松)
        """
        n_samples = probs.shape[0]
        correction = self._compute_finite_sample_correction(n_samples) if self.use_finite_sample_correction else 0.0
        adjusted_alpha = max(self.alpha - correction, 0.0)
        
        if self.use_finite_sample_correction and adjusted_alpha <= 0:
            import warnings
            warnings.warn(
                f"Hoeffding校正项({correction:.4f})≥α({self.alpha:.4f})，"
                f"校准集太小(n={n_samples})。将adjusted_alpha截断为0。"
            )
        
        # 步骤1: 提取各致命类的正样本概率
        class_positive_probs = {}
        for k in self.critical_indices:
            pos_mask = labels[:, k] == 1
            if pos_mask.any():
                class_positive_probs[k] = np.sort(probs[pos_mask, k])
            else:
                class_positive_probs[k] = np.array([])
        
        # 步骤2: 确定μ搜索范围
        # μ=0 时: 各类λ_k都取最大值, 风险最高
        # μ→∞ 时: 各类λ_k都取最小值(lambda_min), 风险→0
        # μ的上界: 当penalty_per_fn足以阻止任何"过桥"
        #   penalty_per_fn = μ·w_k/(n·W_max), 过桥收益最多为lambda_max
        #   μ_max ≈ n·W_max·lambda_max / min(w_k) 即可保证全部λ_k = lambda_min
        w_min_crit = min(self._weight_vector[k] for k in self.critical_indices)
        if w_min_crit <= 0:
            w_min_crit = 1e-10
        mu_max = n_samples * self._W_max * self.lambda_max / w_min_crit * 2.0
        mu_min = 0.0
        
        search_history = []
        
        # 先检查 μ=0 (无约束) 时的风险是否已经满足
        risk_at_0, lambdas_at_0, fns_at_0 = self._compute_risk_for_mu(
            0.0, class_positive_probs, n_samples
        )
        search_history.append((0.0, risk_at_0))
        
        if risk_at_0 <= adjusted_alpha:
            # 无约束解已可行, 直接使用
            optimal_mu = 0.0
            optimal_lambdas = lambdas_at_0
        else:
            # 步骤3: 二分搜索μ*
            # μ越大, 风险越低
            # 找最小μ使得 risk(μ) ≤ adjusted_alpha
            mu_lo = 0.0
            mu_hi = mu_max
            
            # 验证μ_max是否足够
            risk_at_max, _, _ = self._compute_risk_for_mu(
                mu_max, class_positive_probs, n_samples
            )
            search_history.append((mu_max, risk_at_max))
            
            if risk_at_max > adjusted_alpha:
                # μ_max还不够, 继续翻倍
                while risk_at_max > adjusted_alpha:
                    mu_max *= 2.0
                    risk_at_max, _, _ = self._compute_risk_for_mu(
                        mu_max, class_positive_probs, n_samples
                    )
                mu_hi = mu_max
            
            # 二分搜索: 找最小μ使得 risk(μ) ≤ adjusted_alpha
            # (μ越小阈值越高→误报越少, 所以我们要找最小的可行μ)
            n_bisect = 100  # 足够精度
            for _ in range(n_bisect):
                mu_mid = (mu_lo + mu_hi) / 2.0
                risk_mid, lambdas_mid, _ = self._compute_risk_for_mu(
                    mu_mid, class_positive_probs, n_samples
                )
                search_history.append((mu_mid, risk_mid))
                
                if risk_mid <= adjusted_alpha:
                    mu_hi = mu_mid
                    optimal_lambdas = lambdas_mid
                else:
                    mu_lo = mu_mid
                
                # 收敛判断
                if mu_hi - mu_lo < 1e-10:
                    break
            
            optimal_mu = mu_hi
            # 最终用mu_hi (保证可行)求解
            _, optimal_lambdas, _ = self._compute_risk_for_mu(
                optimal_mu, class_positive_probs, n_samples
            )
        
        # 步骤4: 非致命类别使用中位数阈值
        crit_lambdas = list(optimal_lambdas.values())
        default_lambda = float(np.median(crit_lambdas)) if crit_lambdas else 0.5
        
        self.per_class_lambdas = {}
        for k in range(self.num_classes):
            if k in optimal_lambdas:
                self.per_class_lambdas[k] = optimal_lambdas[k]
            else:
                self.per_class_lambdas[k] = default_lambda
        
        self.optimal_lambda = default_lambda  # 代表性全局值
        
        # 计算最终风险
        threshold_vector = np.array([self.per_class_lambdas[k] for k in range(self.num_classes)])
        empirical_risk = self.compute_weighted_fnr(probs, labels, threshold_vector)
        per_class_risks = self.compute_per_class_risks(probs, labels, threshold_vector)
        
        self.calibration_result = CRCResult(
            optimal_lambda=self.optimal_lambda,
            empirical_risk=empirical_risk,
            risk_budget=self.alpha,
            calibration_size=n_samples,
            threshold_strategy='lagrangian',
            per_class_lambdas=self.per_class_lambdas,
            per_class_risks=per_class_risks,
            optimal_mu=optimal_mu,
            use_finite_sample_correction=self.use_finite_sample_correction,
            finite_sample_correction=correction,
            adjusted_alpha=adjusted_alpha,
            lambda_search_history=search_history if return_history else None
        )
        return self.calibration_result
    
    def predict(
        self,
        probs: np.ndarray,
        threshold = None  # Optional[float], Optional[np.ndarray], or None
    ) -> np.ndarray:
        """
        使用校准后的阈值进行预测
        
        当使用类别特定阈值时，自动将per_class_lambdas转换为向量阈值。
        
        Args:
            probs: 预测概率 shape (n_samples, n_classes) 或 (n_classes,)
            threshold: 可选的自定义阈值 (标量或向量)，默认使用校准结果
        
        Returns:
            二值预测 shape same as probs
        """
        if threshold is None:
            if self.per_class_lambdas is not None:
                # 使用类别特定阈值
                threshold = np.array([self.per_class_lambdas[k] for k in range(self.num_classes)])
            elif self.optimal_lambda is not None:
                threshold = self.optimal_lambda
            else:
                raise ValueError("模型未校准，请先调用 calibrate() 方法")
        
        if isinstance(threshold, np.ndarray):
            if probs.ndim == 1:
                return (probs >= threshold).astype(np.int32)
            return (probs >= threshold[np.newaxis, :]).astype(np.int32)
        else:
            return (probs >= threshold).astype(np.int32)
    
    def predict_with_confidence(
        self,
        probs: np.ndarray,
        threshold = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        预测并返回置信度信息
        
        Args:
            probs: 预测概率
            threshold: 决策阈值 (标量或向量)
        
        Returns:
            (predictions, margins) 预测结果和距离各类阈值的边际距离
        """
        if threshold is None:
            if self.per_class_lambdas is not None:
                threshold = np.array([self.per_class_lambdas[k] for k in range(self.num_classes)])
            elif self.optimal_lambda is not None:
                threshold = self.optimal_lambda
            else:
                raise ValueError("模型未校准，请先调用 calibrate() 方法")
        
        if isinstance(threshold, np.ndarray):
            if probs.ndim == 1:
                preds = (probs >= threshold).astype(np.int32)
                margins = np.abs(probs - threshold)
            else:
                preds = (probs >= threshold[np.newaxis, :]).astype(np.int32)
                margins = np.abs(probs - threshold[np.newaxis, :])
        else:
            preds = (probs >= threshold).astype(np.int32)
            margins = np.abs(probs - threshold)
        
        return preds, margins
    
    def get_threshold_vector(self) -> np.ndarray:
        """
        获取校准后的完整阈值向量
        
        Returns:
            shape (num_classes,) 的阈值向量
        """
        if self.per_class_lambdas is not None:
            return np.array([self.per_class_lambdas[k] for k in range(self.num_classes)])
        elif self.optimal_lambda is not None:
            return np.full(self.num_classes, self.optimal_lambda)
        else:
            raise ValueError("模型未校准，请先调用 calibrate() 方法")
    
    def summary(self) -> str:
        """
        返回校准结果的可读摘要
        """
        if self.calibration_result is None:
            return "未校准"
        
        r = self.calibration_result
        lines = [
            f"=== CRC校准摘要 (策略: {r.threshold_strategy}) ===",
            f"风险预算 α: {r.risk_budget:.4f}",
            f"实际风险: {r.empirical_risk:.4f}",
            f"校准集大小: {r.calibration_size}",
        ]
        
        if r.optimal_mu is not None:
            lines.append(f"拉格朗日对偶变量 μ*: {r.optimal_mu:.6f}")
        lines.append("类别特定阈值 (由KKT条件自然推导):")
        if r.per_class_lambdas:
            for k, lam in sorted(r.per_class_lambdas.items()):
                risk_k = r.per_class_risks.get(k, 0) if r.per_class_risks else 0
                w_k = self._weight_vector[k]
                crit = "★" if k in self.critical_indices else " "
                lines.append(
                    f"  [{crit}] 类别{k}: λ={lam:.4f}, "
                    f"w={w_k:.1f}, R_k={risk_k:.4f}"
                )
        
        return "\n".join(lines)


class CRCDecisionModule:
    """
    CRC决策模块 - 与PyTorch模型集成
    
    封装了从模型输出到最终决策的完整流程
    """
    
    def __init__(self, controller: ConformalRiskController):
        self.controller = controller
    
    @torch.no_grad()
    def extract_probabilities(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从模型提取预测概率和标签
        
        Args:
            model: 训练好的多标签分类模型
            dataloader: 数据加载器
            device: 计算设备
        
        Returns:
            (probs, labels) 概率和标签数组
        """
        model.eval()
        all_probs = []
        all_labels = []
        
        for images, labels in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            all_probs.append(probs)
            all_labels.append(labels.numpy())
        
        return np.vstack(all_probs), np.vstack(all_labels)
    
    def calibrate_from_dataloader(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        device: torch.device
    ) -> CRCResult:
        """
        从dataloader校准CRC
        
        Args:
            model: 训练好的模型
            dataloader: 校准集dataloader
            device: 计算设备
        
        Returns:
            CRCResult
        """
        probs, labels = self.extract_probabilities(model, dataloader, device)
        return self.controller.calibrate(probs, labels, return_history=True)
    
    @torch.no_grad()
    def predict_batch(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        device: torch.device
    ) -> np.ndarray:
        """
        批量预测
        
        Args:
            model: 模型
            images: 输入图像 tensor
            device: 设备
        
        Returns:
            二值预测数组
        """
        model.eval()
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        return self.controller.predict(probs)


def create_crc_controller_from_config(config) -> ConformalRiskController:
    """从ProjectConfig创建CRC控制器"""
    return ConformalRiskController(
        num_classes=config.model.num_classes,
        critical_indices=config.get_critical_indices(),
        weights=config.get_weights(),
        alpha=config.crc.alpha,
        lambda_min=config.crc.lambda_min,
        lambda_max=config.crc.lambda_max,
        lambda_step=config.crc.lambda_step,
        threshold_strategy=config.crc.threshold_strategy,
        use_finite_sample_correction=config.crc.use_finite_sample_correction,
    )


if __name__ == "__main__":
    print("=" * 60)
    print("CRC模块测试 - 拉格朗日对偶优化")
    print("=" * 60)

    np.random.seed(42)
    n_samples = 1000
    n_classes = 8

    probs = np.random.rand(n_samples, n_classes)
    labels = (np.random.rand(n_samples, n_classes) > 0.7).astype(float)

    weights = {0: 10.0, 1: 10.0, 2: 10.0, 3: 5.0, 4: 1.0, 5: 1.0, 6: 2.0, 7: 1.0}
    critical = [0, 1, 2, 3]

    ctrl = ConformalRiskController(
        num_classes=n_classes, critical_indices=critical, weights=weights,
        alpha=0.05, threshold_strategy='lagrangian'
    )
    result = ctrl.calibrate(probs, labels, return_history=True)
    print(ctrl.summary())

    print(f"\n风险预算 α: {0.05:.4f}")
    print(f"实际风险:   {result.empirical_risk:.4f}")
    print(f"阈值向量:   {ctrl.get_threshold_vector()}")

    test_probs = np.random.rand(5, n_classes)
    preds = ctrl.predict(test_probs)
    print(f"\n预测结果维度: {preds.shape}")
