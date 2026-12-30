import math
import numpy as np

from MergingMethods import DistributionFunction

class GoodnessOfFit:
    @staticmethod
    def HigherCriticism(p_values, alpha_0 :float = 0.5, modified = False):
        if (alpha_0 <= 0) and alpha_0 > 0.5:
            raise ValueError("The alpha has to be in the interval of (0,0.5]")
                
        p = np.sort(np.array(p_values, dtype = float))
        n = len(p)
        if n == 0: raise ValueError("p_values cannot be empty")
        
        max_idx = max(1, int(np.floor(alpha_0 * n)))
        i = np.arange(1, max_idx + 1)
        p_sub = p[:max_idx]
        
        #for HC+ modification as p_(1) get too close to 0
        if modified:
            valid = p_sub >= (1.0 / n)
            i = i[valid]
            p_sub = p_sub[valid]
            if len(p_sub) == 0: return 0.0
            
        num = (i / n) - p_sub
        den = np.sqrt(p_sub * (1.0 - p_sub))
        HC_score = np.sqrt(n) * (num / den)
        
        return float(np.max(HC_score))
    
    @staticmethod
    def BerkJones(cls, p_values, alpha_0: float = 0.5, return_negative_log: bool = True):
        p = np.sort(np.asarray(p_values, dtype = float))
        n = len(p)
        
        if n == 0: raise ValueError("p_values cannot be empty")
        
        max_idx = max(1, int(np.floor(alpha_0 * n)))
        min_beta_pval = 1.0
        
        for i in range(1, max_idx + 1):
            local_pval = DistributionFunction.beta_cdf_int(float(p[i-1]), r = i, L= n-i+1)
            if local_pval < min_beta_pval:
                min_beta_pval = local_pval
                
        if not return_negative_log: return float(min_beta_pval)
        
        epsilon = np.finfo(float).tiny
        return float(-math.log(max(min_beta_pval, eps)))
    
        
        
            
        