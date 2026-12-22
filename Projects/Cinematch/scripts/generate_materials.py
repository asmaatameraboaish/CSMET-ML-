"""Generate presentation and PDF from the actual persisted evaluation output."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS, ROOT

def main() -> None:
    if not RESULTS.exists():
        raise FileNotFoundError("Actual evaluation results are required. Run `python scripts/evaluate_models.py` first.")
    results = json.loads(RESULTS.read_text())
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    metadata = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=12))
    story = [Paragraph("CineMatch: Smart Movie Recommendation System", styles["Title"]), Spacer(1, 18)]
    story += [Paragraph("Final Validation Report", styles["Heading1"]), Paragraph("This report documents the final executable system, its real MovieLens 1M inputs, leakage-safe model selection, and complete chronological test evaluation.", styles["BodyText"]), Spacer(1, 12)]
    story += [Paragraph("Abstract", styles["Heading2"]), Paragraph("CineMatch compares a Bayesian popularity baseline, Surprise biased SVD matrix factorisation, TF-IDF genre matching, and a normalized hybrid ranker. The application serves established MovieLens users through the hybrid model and cold-start local users through a content profile built from their stored ratings.", styles["BodyText"])]
    story += [Paragraph("Dataset and preprocessing", styles["Heading2"]), Paragraph(f"Validated MovieLens 1M data contains {metadata['eda']['ratings']:,} ratings from {metadata['eda']['users']:,} users and {metadata['eda']['catalog_movies']:,} catalog movies. The loader found {metadata['quality']['invalid_ratings']} invalid ratings, {metadata['quality']['duplicate_pairs_removed']} duplicate pairs, and no unknown references. Per-user chronological splitting produced {metadata['split_rows']['train']:,} training, {metadata['split_rows']['validation']:,} validation, and {metadata['split_rows']['test']:,} test interactions.", styles["BodyText"])]
    chart = ROOT / "artifacts" / "eda_rating_distribution.png"
    if chart.exists(): story += [Spacer(1, 8), Image(str(chart), width=5.8*inch, height=3.25*inch)]
    story += [PageBreak(), Paragraph("Methods", styles["Heading1"])]
    story += [Paragraph("Collaborative filtering", styles["Heading2"]), Paragraph("Surprise SVD learns a biased matrix-factorisation estimate r-hat(ui) = mu + bu + bi + qi transpose pu. The selected configuration uses 100 latent factors, 30 epochs, learning rate 0.005, regularization 0.02, and random state 42. It was selected by validation NDCG@10 over all eligible validation users, then refit on train plus validation data.", styles["BodyText"])]
    story += [Paragraph("Content and hybrid ranking", styles["Heading2"]), Paragraph("TF-IDF converts only real pipe-delimited MovieLens genre tokens into sparse vectors. A centered rating-minus-3 weighted profile generates cosine scores. Hybrid combines normalized SVD and content scores. Alpha 0.8 was selected on validation. New local profiles use the content model immediately because they have no learned SVD latent vector.", styles["BodyText"])]
    story += [Paragraph("Local SVD fold-in and modern discovery", styles["Heading2"]), Paragraph("Eligible local profiles with at least five known 1M ratings use regularized least squares to estimate only a new user bias and latent vector against fixed trained item factors. Fewer ratings invoke an explicit content fallback. A separate optional MovieLens 32M metadata catalog provides modern browsing, genre similarity, and content discovery; titles without a conservative 1M identity match never receive a fabricated SVD prediction.", styles["BodyText"])]
    story += [Paragraph("Evaluation protocol", styles["Heading2"]), Paragraph("Relevant items have held-out ratings of at least 4. Candidate sets exclude each user's train and validation history. Precision@10, Recall@10, NDCG@10, and catalog coverage are averaged over eligible users. RMSE and MAE apply only to SVD's 1-5 rating predictions; hybrid is a ranking blend and has no calibrated rating metric.", styles["BodyText"])]
    story += [PageBreak(), Paragraph("Complete held-out results", styles["Heading1"]), Paragraph(results["evaluation_scope"], styles["BodyText"]), Spacer(1, 10)]
    table_data = [["Model", "P@10", "R@10", "NDCG@10", "Coverage"]]
    for key, label in (("popularity", "Popularity"), ("content", "Content TF-IDF"), ("collaborative_svd", "Collaborative SVD"), ("hybrid", "Hybrid alpha=0.8")):
        row = results[key]
        table_data.append([label, f"{row['precision_at_10']:.4f}", f"{row['recall_at_10']:.4f}", f"{row['ndcg_at_10']:.4f}", f"{row['catalog_coverage']:.2%}"])
    table = Table(table_data, colWidths=[1.65*inch, .85*inch, .85*inch, .95*inch, 1.05*inch])
    table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#275D8C")), ("TEXTCOLOR", (0,0), (-1,0), colors.white), ("GRID", (0,0), (-1,-1), .3, colors.grey), ("ALIGN", (1,1), (-1,-1), "RIGHT"), ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#F3F6F8")), ("PADDING", (0,0), (-1,-1), 6)]))
    story += [table, Spacer(1, 12), Paragraph(f"SVD test RMSE: {results['collaborative_svd']['rmse']:.4f}; MAE: {results['collaborative_svd']['mae']:.4f}.", styles["BodyText"])]
    story += [Paragraph("Interpretation and limitations", styles["Heading2"]), Paragraph("Popularity achieved the highest NDCG@10 in this experiment. The hybrid improved recall and coverage but did not outperform popularity or SVD in NDCG. Genre-only metadata limits content quality. Local ratings persist in SQLite and update content recommendations immediately, but they do not update offline SVD factors until a retraining run. Coverage is measured; a separate intra-list diversity reranker remains future work.", styles["BodyText"])]
    story += [Paragraph("References", styles["Heading2"]), Paragraph("Harper, F. M., and J. A. Konstan. The MovieLens Datasets: History and Context. ACM TIIS, 2015. doi:10.1145/2827872.<br/>GroupLens Research. MovieLens 1M Dataset. grouplens.org/datasets/movielens/1m/.<br/>Surprise documentation. surprise.readthedocs.io/.<br/>scikit-learn documentation. scikit-learn.org/.", styles["Small"])]
    SimpleDocTemplate(str(ROOT / "report" / "final_report.pdf"), pagesize=letter, title="CineMatch Final Report").build(story)

    from pptx import Presentation
    from pptx.util import Inches, Pt
    slides = [
        ("CineMatch", "Smart Movie Recommendation System\nMovieLens 1M • SVD • TF-IDF • Hybrid"),
        ("Problem", "Rank unseen movies for existing users and responsibly address cold start."),
        ("Objectives", "Real trained models\nLeakage-safe temporal evaluation\nInteractive, persistent application"),
        ("Recommendation systems", "Collaborative filtering learns from ratings. Content-based filtering learns from item attributes."),
        ("Collaborative filtering", "Surprise SVD is biased matrix factorisation optimized by stochastic gradient descent."),
        ("SVD formulation", "r̂ui = μ + bu + bi + qiᵀpu\nLearned biases and latent vectors predict unknown ratings."),
        ("Content-based filtering", "TF-IDF turns pipe-delimited MovieLens genres into sparse vectors; cosine similarity matches profiles to movies."),
        ("Dataset", "Official GroupLens MovieLens 1M\nratings.dat, movies.dat, users.dat\nOnly real titles and genres are used."),
        ("Preprocessing", "Validate IDs and ratings; preserve timestamps; newest duplicate pair wins; preserve Film-Noir and Sci-Fi tokens."),
        ("Temporal workflow", "Oldest 70%: train → next 10%: validation → latest 20%: untouched test"),
        ("Hybrid ranker", f"normalized SVD + content score\nSelected validation alpha: {results['hybrid_alpha']}"),
        ("Cold start", "New local users rate a few movies → centered genre profile → immediate content recommendations."),
        ("Local SVD fold-in", "Five known 1M ratings are required.\nCineMatch estimates a local user bias and latent vector while holding trained item factors fixed."),
        ("Modern movie discovery", "Optional MovieLens 32M metadata catalog\n87,585 movies through 2023\nContent and similarity only for titles without a trained 1M SVD factor."),
        ("System architecture", "Dataset → preprocessing → model artifacts → recommendation service → Streamlit\nSQLite persists local ratings and watchlists."),
        ("Application features", "Search • genre filters • demo users • onboarding • ratings • similar movies • watchlists • insights"),
        ("Evaluation metrics", "RMSE/MAE for rating prediction; Precision@10, Recall@10, NDCG@10, catalog coverage for ranking."),
        ("Actual results", "\n".join(f"{name}: NDCG@10={results[name].get('ndcg_at_10', 0):.4f}" for name in ('popularity','content','collaborative_svd','hybrid'))),
        ("Limitations", "Genre-only content; local ratings do not alter offline SVD until retraining; offline metrics do not replace user studies."),
        ("Future work", "Governed richer metadata, diversity-aware reranking, periodic retraining, online evaluation."),
        ("Conclusion", "CineMatch combines genuinely trained collaborative and content models with explicit cold-start behavior."),
    ]
    presentation = Presentation()
    for title, body in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[1]); slide.shapes.title.text = title; slide.placeholders[1].text = body
        for paragraph in slide.placeholders[1].text_frame.paragraphs: paragraph.font.size = Pt(22)
    presentation.save(ROOT / "presentation" / "project_presentation.pptx")
    print("Wrote report/final_report.pdf and presentation/project_presentation.pptx")

if __name__ == "__main__": main()

