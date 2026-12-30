import math
import numpy as np


class DistributionFunction:
    @staticmethod
    def chi2_cdf_2L(x, L: int, survival: bool = False):
        if not isinstance(L, (int, np.integer)) or L < 1:
            raise ValueError("L must be a positive integer (L >= 1)")

        x_arr = np.asarray(x, dtype=float)
        half_x = np.maximum(x_arr, 0.0) / 2.0
        term = np.ones_like(half_x)
        total_sum = np.ones_like(half_x)

        for j in range(1, L):
            term *= half_x / j
            total_sum += term

        sf = np.exp(-half_x) * total_sum

        if survival:
            res = np.where(x_arr <= 0.0, 1.0, sf)
        else:
            res = np.where(x_arr <= 0.0, 0.0, 1.0 - sf)

        return float(res) if np.isscalar(x) else res

    @staticmethod
    def pdfnormdist(z):
        z_arr = np.asarray(z, dtype=float)
        res = np.exp(-0.5 * z_arr**2) / math.sqrt(2.0 * math.pi)
        return float(res) if np.isscalar(z) else res

    @staticmethod
    def cdfnormdist(z):
        """Standard normal CDF: needed to convert Stouffer's Z back to a p-value."""
        z_arr = np.asarray(z, dtype=float)
        erf_vec = np.vectorize(math.erf, otypes=[float])
        res = 0.5 * (1.0 + erf_vec(z_arr / math.sqrt(2.0)))
        return float(res) if np.isscalar(z) else res

    @staticmethod
    def inverse_pdfnormdist(p):
        """Inverse standard normal CDF (Probit / PPF)."""
        p_arr = np.asarray(p, dtype=float)
        if np.any((p_arr < 0.0) | (p_arr > 1.0)):
            raise ValueError("Probabilities must be between 0 and 1.")

        a = (-3.969683028665376e+01,  2.209460984245205e+02,
             -2.759285104469687e+02,  1.383577518672690e+02,
             -3.066479806614716e+01,  2.506628277459239e+00)
        b = (-5.447609879822406e+01,  1.615858368580409e+02,
             -1.556989798598866e+02,  6.680131188771972e+01,
             -1.328068155288572e+01)
        c = (-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
              4.374664141464968e+00,  2.938163982698783e+00)
        d = ( 7.784695709041462e-03,  3.224671290700398e-01,
              2.445134137142996e+00,  3.754408661907416e+00)

        p_low = 0.02425
        p_high = 1.0 - p_low
        z = np.zeros_like(p_arr)

        mask_mid = (p_arr >= p_low) & (p_arr <= p_high)
        if np.any(mask_mid):
            q = p_arr[mask_mid] - 0.5
            r = q * q
            num = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q
            den = ((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0
            z[mask_mid] = num / den

        mask_low = (p_arr > 0.0) & (p_arr < p_low)
        if np.any(mask_low):
            q = np.sqrt(-2.0 * np.log(p_arr[mask_low]))
            num = ((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]
            den = (((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0
            z[mask_low] = num / den

        mask_high = (p_arr > p_high) & (p_arr < 1.0)
        if np.any(mask_high):
            q = np.sqrt(-2.0 * np.log(1.0 - p_arr[mask_high]))
            num = ((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]
            den = (((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0
            z[mask_high] = -(num / den)

        z = np.where(p_arr == 0.0, -np.inf, z)
        z = np.where(p_arr == 1.0, np.inf, z)

        return float(z) if np.isscalar(p) else z
    
    @staticmethod
    def beta_cdf_int(x, r: int, L: int):
        if not (1 <= r <= L):
            raise ValueError(f"r must be an integer between 1 and L ({L}).")
        
        x_arr = np.asarray(x, dtype = float)
        x_safe = np.clip(x_arr, 1e-300, 1.0 - 1e-16)
        j_vals = np.arange(r, L + 1, dtype = float)
        
        log_comb = np.array([math.lgamma(L + 1) - math.lgamma(j + 1) - math.lgamma(L - j + 1) for j in j_vals], dtype = float)
        
        x_exp = np.expand_dims(x_safe, axis = 1)
        log_terms = log_comb + j_vals * np.log(x_exp) + (L - j_vals) * np.log1p(-x_exp)
        
        res = np.sum(np.exp(log_terms), axis=-1)
        res = np.where(x_arr <= 0.0, 0.0, res)
        res = np.where(x_arr >= 1.0, 1.0, res)

        return float(res) if np.isscalar(x) else res

    @staticmethod
    def Irwin_Hall_cdf(s, L: int):
        if not isinstance(L, (int, np.integer)) or L < 1:
            raise ValueError("L must be a positive integer (L >= 1).")

        s_arr = np.asarray(s, dtype=float)

        # Fallback to Normal approximation for large L to avoid alternating-sum cancellation
        if L > 15:
            z = (s_arr - L / 2.0) / math.sqrt(L / 12.0)
            res = DistributionFunction.cdfnormdist(z)
        else:
            # Exact Irwin-Hall formula for L <= 15
            # Note: C(L, k) / L! = 1 / (k! * (L - k)!)
            k_vals = np.arange(0, L + 1, dtype=float)
            signs = (-1.0) ** k_vals
            inv_fact = np.array(
                [1.0 / (math.factorial(int(k)) * math.factorial(L - int(k))) for k in k_vals],
                dtype=float
            )

            # Expand dimensions to broadcast over all possible k = 0..L
            s_exp = np.expand_dims(s_arr, axis=-1)
            diff = np.maximum(s_exp - k_vals, 0.0)  # Automatically zeroes out terms where k > floor(s)

            terms = signs * inv_fact * (diff ** L)
            res = np.sum(terms, axis=-1)

        # Enforce exact support boundaries [0, L]
        res = np.where(s_arr <= 0.0, 0.0, res)
        res = np.where(s_arr >= L, 1.0, res)

        return float(res) if np.isscalar(s) else res
    
    @staticmethod
    def t_student_cdf(s, df: float, steps: int = 200):
        t_arr = np.asarray(s, dtype=float)
        abs_t = np.abs(t_arr)
        log_c = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
        c = math.exp(log_c)
        u = np.linspace(0.0, 1.0, steps + 1)
        grid = np.expand_dims(abs_t, axis = -1) * u
        pdf_vals = c * (1.0 + (grid ** 2) / df) ** (-0.5 * (df + 1.0))
        
        #Simpson integration weight rule
        weight = np.ones(steps + 1)
        weight[1:-1:2] = 4
        weight[2:-2:2] = 2
        
        area_0_to_t = (abs_t / (3.0 * steps)) * np.sum(pdf_vals * weight, axis = -1)
        res = np.where(t_arr >= 0.0, 0.5 + area_0_to_t, 0.5 - area_0_to_t)
        return float(res) if np.isscalar(s) else res
    

class IndependenceBasedRules:
    def __init__(self, p_values):
        p_arr = np.asarray(p_values, dtype=float)
        if np.any((p_arr <= 0.0) | (p_arr >= 1.0)):
            raise ValueError("All p-values must be strictly between 0 and 1 (0 < p < 1).")
        self.L = p_arr.shape[-1]
        self.p_arr = p_arr

    def Fisher_method(self):
        stat = -2.0 * np.sum(np.log(self.p_arr), axis=-1)
        # survival=True already computes the upper-tail p-value
        combined_p = DistributionFunction.chi2_cdf_2L(stat, L=self.L, survival=True)
        return float(combined_p) if stat.ndim == 0 else combined_p

    def Pearson_method(self):
        stat = -2.0 * np.sum(np.log(1.0 - self.p_arr), axis=-1)
        # Small p-values make stat small, so use lower tail (survival=False)
        combined_p = DistributionFunction.chi2_cdf_2L(stat, L=self.L, survival=False)
        return float(combined_p) if stat.ndim == 0 else combined_p

    def Stouffer_method(self):
        z_scores = DistributionFunction.inverse_pdfnormdist(self.p_arr)
        z_stat = np.sum(z_scores, axis=-1) / math.sqrt(self.L)
        combined_p = DistributionFunction.cdfnormdist(z_stat)
        return float(combined_p) if z_stat.ndim == 0 else combined_p

    def TippettSidak_method(self):
        min_p = np.min(self.p_arr, axis=-1)
        combined_p = 1.0 - (1.0 - min_p)**self.L
        return float(combined_p) if np.ndim(combined_p) == 0 else combined_p
    
    def Wilkinson_method(self, r: int = 1): #basically the cdf of Beta, also for r = 1 is identical to Tipped Sidak, and r = L is max p-val
        if not isinstance(r, (int, np.integer)) or not (1 <= r <= self.L):
            raise ValueError(f"r must be an integer between 1 and {self.L}.")
        if r == 1:
            return self.TippettSidak_method()

        p_sorted = np.sort(self.p_arr, axis=-1)
        p_r = p_sorted[..., r - 1]

        combined_p = DistributionFunction.beta_cdf_int(p_r, r=r, L=self.L)
        return float(combined_p) if np.ndim(combined_p) == 0 else combined_p
        
    def Edgington_method(self):  #summing everything and then evaluates IrwinHall cdf
        stat = np.sum(self.p_arr, axis = -1)
        combined_p = DistributionFunction().Irwin_Hall_cdf(stat, L = self.L)
        return float(combined_p) if np.ndim(combined_p) == 0 else combined_p
    
    def Logit_method(self): #or 
        stat = np.sum(np.log1p(-self.p_arr) - np.log(self.p_arr), axis=-1)
        df = 5 * self.L + 4
        t_stat = stat * math.sqrt((3.0 * df) / (self.L * (math.pi ** 2) * (5 * self.L + 2)))
        combined_p = DistributionFunction().t_student_cdf(-t_stat, df = df) #estimation of the t student cdf
        return float(combined_p) if np.ndim(combined_p) == 0 else combined_p

class OrderStatisticsRules:
    pass


class GeneralizedMeans: #aka Vovk and Wang
    def __init__(self, r, L):
        pass