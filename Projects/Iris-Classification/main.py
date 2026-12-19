"""
Iris Flower Classification Application Launcher
"""

import os
import sys
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)


def run_benchmarking():
    from ml_engine import IrisMLEngine
    engine = IrisMLEngine()
    print("\n" + "-" * 86)
    print("IRIS SPECIES CLASSIFICATION - MODEL COMPARISON")
    print("-" * 86)
    print(f"{'Model':<22} | {'Accuracy':<9} | {'F1-Score':<9} | {'ROC-AUC':<9} | {'5-Fold CV':<20}")
    print("-" * 86)
    for name, res in engine.evaluation_results.items():
        print(
            f"{name:<22} | {res['accuracy']*100:6.2f}%  | {res['f1_score']*100:6.2f}%  | "
            f"{res['roc_auc']*100:6.2f}%  | {res['cv_mean']*100:6.2f}% +/- {res['cv_std']*100:4.2f}%"
        )
    print("-" * 86)
    return engine


def main():
    parser = argparse.ArgumentParser(description="Iris Flower Classification Launcher")
    parser.add_argument("--gui", action="store_true", help="Launch Desktop GUI (default)")
    parser.add_argument("--train", "--cli", dest="train", action="store_true", help="Run training and print metrics")
    parser.add_argument("--report", action="store_true", help="Generate Word report (.docx)")
    parser.add_argument("--plots", action="store_true", help="Generate evaluation diagrams")
    parser.add_argument("--test", action="store_true", help="Run unit tests")

    args = parser.parse_args()

    if args.train:
        engine = run_benchmarking()
        plots = engine.generate_all_plots()
        print(f"\nSaved {len(plots)} diagrams and metrics files in 'visualizations/'")
    elif args.report:
        from generate_ml_report import create_report
        create_report()
    elif args.plots:
        from ml_engine import IrisMLEngine
        engine = IrisMLEngine()
        plots = engine.generate_all_plots()
        for k, v in plots.items():
            print(f"  {k}: {v}")
    elif args.test:
        import unittest
        import test_ml
        suite = unittest.TestLoader().loadTestsFromModule(test_ml)
        unittest.TextTestRunner(verbosity=2).run(suite)
    else:
        from ml_gui import launch_gui
        launch_gui()


if __name__ == "__main__":
    main()
