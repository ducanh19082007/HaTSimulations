from 

if __name__ == "__main__":
    p_sample = [0.01, 0.04, 0.12, 0.03]
    rules = IndependenceBasedRules(p_sample)

    print("Fisher:        ", f"{rules.Fisher_method():.6f}")
    print("Pearson:       ", f"{rules.Pearson_method():.6f}")
    print("Stouffer:      ", f"{rules.Stouffer_method():.6f}")
    print("Tippett-Sidak: ", f"{rules.TippettSidak_merge():.6f}")
    print("Wilkinson(r=2):", f"{rules.Wilkinson_method(r=2):.6f}")
    print("Edgington:     ", f"{rules.Edgington_method():.6f}")
    print("Logit (exact t):", f"{rules.Logit_method():.6f}")