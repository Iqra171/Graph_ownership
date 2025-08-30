# run_demo.py
import argparse
from src.train_target import train_masked_target
from src.extract_surrogates import query_target_posteriors, train_surrogate_from_queries
from src.train_ownership import build_ownership_dataset, train_ownership
from src.verify import verify_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="Cora", help="Dataset name (Cora, CiteSeer, PubMed)")
    parser.add_argument("--mask_ratio", type=float, default=0.12, help="Feature mask ratio for target model")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs for GNNs")
    parser.add_argument("--device", type=str, default="cuda", help="Device: cuda or cpu")
    args = parser.parse_args()

    print("=== Step 1: Train masked target model ===")
    target_ckpt = train_masked_target(dataset_name=args.dataset,
                                      mask_ratio=args.mask_ratio,
                                      hidden=64,
                                      epochs=args.epochs,
                                      seed=0,
                                      device=args.device)

    print("\n=== Step 2: Query target for soft labels ===")
    queried_path = query_target_posteriors(target_ckpt, dataset_name=args.dataset, device=args.device)

    print("\n=== Step 3: Train surrogate attacker model ===")
    surrogate_ckpt = train_surrogate_from_queries(queried_path,
                                                  model_type="GraphSAGE",
                                                  epochs=args.epochs,
                                                  seed=1,
                                                  device=args.device)

    print("\n=== Step 4: Train independent clean model ===")
    independent_ckpt = train_masked_target(dataset_name=args.dataset,
                                           mask_ratio=0.0,  # no masking = independent
                                           hidden=64,
                                           epochs=args.epochs,
                                           seed=2,
                                           device=args.device)

    print("\n=== Step 5: Build ownership dataset (independent=0, shadow=1) ===")
    X, y = build_ownership_dataset(target_ckpt=target_ckpt,
                                   independent_ckpts=[independent_ckpt],
                                   shadow_ckpts=[surrogate_ckpt],
                                   dataset_name=args.dataset,
                                   device=args.device)

    print("\n=== Step 6: Train ownership classifier ===")
    ownership_ckpt = train_ownership(X, y, epochs=200, seed=3, device=args.device)

    print("\n=== Step 7: Verify surrogate model ===")
    is_extracted, vote_ratio = verify_candidate(candidate_ckpt=surrogate_ckpt,
                                                target_ckpt=target_ckpt,
                                                ownership_ckpt=ownership_ckpt,
                                                dataset_name=args.dataset,
                                                device=args.device)

    print("\n=== FINAL RESULT ===")
    print(f"Candidate model classified as EXTRACTED={is_extracted} (vote_ratio={vote_ratio:.2f})")


if __name__ == "__main__":
    main()
