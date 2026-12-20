from statistics import mean

COUNTS = {
    "Goods": (315, (290, 306), (290, 306)),
    "Transport": (745, (706, 761), (706, 761)),
    "Realty": (157, (139, 152), (140, 153)),
    "Services": (47, (38, 42), (38, 42)),
}


def main():
    plain, sspt = [], []
    for vertical, (target, (c1, p1), (c2, p2)) in COUNTS.items():
        plain.append(2 * c1 / (p1 + target))
        sspt.append(2 * c2 / (p2 + target))
        print(f"{vertical} | QA {plain[-1]:.2%} | SSPT + QA {sspt[-1]:.2%}")
    print(f"Macro-F1 | QA {mean(plain):.2%} | SSPT + QA {mean(sspt):.2%}")


if __name__ == "__main__":
    main()
