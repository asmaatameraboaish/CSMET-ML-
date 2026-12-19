"""
Iris Flower Classification Desktop Application
Clean, minimal, symbol-free bilingual interface
"""

import os
import sys
import tkinter as tk
import customtkinter as ctk
from PIL import Image, ImageTk

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
from ml_engine import IrisMLEngine

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class IrisApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Iris Flower Classifier")
        self.geometry("1160x760")
        self.minsize(1020, 680)

        self.engine = IrisMLEngine()

        viz_dir = os.path.join(BASE_DIR, "visualizations")
        if not os.path.exists(os.path.join(viz_dir, "roc_curves.png")):
            self.engine.generate_all_plots(viz_dir)

        self.species_meta = {
            "Iris Setosa": {
                "title": "Iris Setosa (سيتوسا)",
                "color": "#2b8a3e",
                "text_highlight": "#69db7c",
                "bg_box": "#1b4332",
                "desc": "تتميز ببتلات قصيرة جداً (الطول أقل من 2.5 سم والعرض أقل من 0.8 سم) وتنفصل بوضوح تام عن باقي الفصائل.",
                "typical": (5.0, 3.4, 1.5, 0.2)
            },
            "Iris Versicolor": {
                "title": "Iris Versicolor (فيرسيكولور)",
                "color": "#1f6aa5",
                "text_highlight": "#74c0fc",
                "bg_box": "#183b56",
                "desc": "فصيلة متوسطة القياسات (طول البتلة بين 3.0 و 4.9 سم وعرضها بين 1.0 و 1.6 سم).",
                "typical": (5.9, 2.7, 4.2, 1.3)
            },
            "Iris Virginica": {
                "title": "Iris Virginica (فيرجينيكا)",
                "color": "#d9480f",
                "text_highlight": "#ffa94d",
                "bg_box": "#5c2406",
                "desc": "الفصيلة الأكبر حجماً (طول البتلة أكبر من 5.0 سم وعرضها أكبر من 1.7 سم).",
                "typical": (6.5, 3.0, 5.5, 2.0)
            }
        }

        self.diagram_catalog = [
            ("مقارنة أداء النماذج (Model Benchmarking)", "model_benchmarking.png"),
            ("هيكل شجرة القرار (Decision Tree)", "decision_tree_architecture.png"),
            ("مصفوفات الالتباس (Confusion Matrices)", "confusion_matrices.png"),
            ("حدود الفصل ثنائية الأبعاد (Decision Boundaries)", "decision_boundaries_2d.png"),
            ("منحنيات ROC-AUC", "roc_curves.png"),
            ("أهمية الخصائص (Feature Importance)", "feature_importance.png"),
            ("توزيع البيانات (Feature Distributions)", "feature_distributions.png"),
            ("مصفوفة الارتباط (Correlation Matrix)", "correlation_heatmap.png"),
        ]

        self.create_layout()
        self.update_prediction()

    def create_layout(self):
        header = ctk.CTkFrame(self, corner_radius=0, fg_color="#141e2b", height=64)
        header.pack(fill="x", side="top")

        title_box = ctk.CTkFrame(header, fg_color="transparent")
        title_box.pack(side="left", padx=22, pady=10)

        ctk.CTkLabel(
            title_box,
            text="Iris Flower Species Classifier",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#e9ecef"
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_box,
            text="أدخل قياسات الزهرة بالسنتيمتر للحصول على التصنيف الفوري ومقارنة النماذج",
            font=ctk.CTkFont(size=12),
            text_color="#adb5bd"
        ).pack(anchor="w")

        actions_box = ctk.CTkFrame(header, fg_color="transparent")
        actions_box.pack(side="right", padx=20, pady=12)

        ctk.CTkButton(
            actions_box,
            text="فتح التقرير (Word)",
            width=130,
            height=34,
            fg_color="#1f6aa5",
            hover_color="#185382",
            command=self.open_word_report
        ).pack(side="left", padx=5)

        ctk.CTkButton(
            actions_box,
            text="مجلد الرسومات",
            width=125,
            height=34,
            fg_color="#2b8a3e",
            hover_color="#237032",
            command=self.open_visualizations_folder
        ).pack(side="left", padx=5)

        main_body = ctk.CTkFrame(self, fg_color="transparent")
        main_body.pack(fill="both", expand=True, padx=14, pady=12)

        left_panel = ctk.CTkFrame(main_body, width=370, corner_radius=12)
        left_panel.pack(side="left", fill="y", padx=(0, 14))
        left_panel.pack_propagate(False)

        right_panel = ctk.CTkFrame(main_body, corner_radius=12, fg_color="transparent")
        right_panel.pack(side="right", fill="both", expand=True)

        self.build_left_panel(left_panel)
        self.build_right_panel(right_panel)

    def build_left_panel(self, parent):
        ctk.CTkLabel(
            parent,
            text="بيانات العينة",
            font=ctk.CTkFont(size=16, weight="bold"),
            text_color="#74c0fc"
        ).pack(anchor="w", padx=18, pady=(14, 6))

        ctk.CTkLabel(
            parent,
            text="النموذج المستخدم:",
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", padx=18, pady=(4, 3))

        self.model_var = ctk.StringVar(value="Random Forest")
        self.model_dropdown = ctk.CTkOptionMenu(
            parent,
            variable=self.model_var,
            values=list(self.engine.models.keys()),
            height=32,
            command=lambda _: self.update_prediction()
        )
        self.model_dropdown.pack(fill="x", padx=18, pady=(0, 10))

        ctk.CTkLabel(
            parent,
            text="القياسات بالسنتيمتر (حرك المؤشر أو اكتب الرقم):",
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", padx=18, pady=(2, 4))

        self.sliders = {}
        slider_defs = [
            ("sepal_length", "طول السبلة (Sepal Length)", 4.0, 8.0, 5.1),
            ("sepal_width", "عرض السبلة (Sepal Width)", 2.0, 4.5, 3.5),
            ("petal_length", "طول البتلة (Petal Length)", 1.0, 7.0, 1.4),
            ("petal_width", "عرض البتلة (Petal Width)", 0.1, 2.5, 0.2)
        ]

        for key, label_text, min_val, max_val, def_val in slider_defs:
            f_box = ctk.CTkFrame(parent, fg_color="#1d283a", corner_radius=8)
            f_box.pack(fill="x", padx=16, pady=4)

            hdr = ctk.CTkFrame(f_box, fg_color="transparent")
            hdr.pack(fill="x", padx=10, pady=(6, 2))

            lbl = ctk.CTkLabel(hdr, text=label_text, font=ctk.CTkFont(size=12, weight="bold"))
            lbl.pack(side="left")

            entry_var = ctk.StringVar(value=f"{def_val:.1f}")
            entry = ctk.CTkEntry(hdr, textvariable=entry_var, width=60, height=26, justify="center",
                                 font=ctk.CTkFont(size=12, weight="bold"))
            entry.pack(side="right")
            entry.bind("<Return>", lambda event, k=key: self.on_entry_commit(k))
            entry.bind("<FocusOut>", lambda event, k=key: self.on_entry_commit(k))

            slider = ctk.CTkSlider(
                f_box,
                from_=min_val,
                to=max_val,
                number_of_steps=int((max_val - min_val) * 10),
                command=lambda val, k=key: self.on_slider_change(k, val)
            )
            slider.set(def_val)
            slider.pack(fill="x", padx=10, pady=(2, 8))

            self.sliders[key] = {
                "slider": slider,
                "entry_var": entry_var,
                "min": min_val,
                "max": max_val
            }

        ctk.CTkLabel(
            parent,
            text="أمثلة سريعة:",
            font=ctk.CTkFont(size=12, weight="bold")
        ).pack(anchor="w", padx=18, pady=(10, 4))

        presets_frame = ctk.CTkFrame(parent, fg_color="transparent")
        presets_frame.pack(fill="x", padx=16, pady=2)

        ctk.CTkButton(
            presets_frame, text="Setosa", height=32, fg_color="#2b8a3e", hover_color="#237032",
            command=lambda: self.apply_preset("Iris Setosa")
        ).pack(side="left", padx=(0, 4), expand=True, fill="x")

        ctk.CTkButton(
            presets_frame, text="Versicolor", height=32, fg_color="#1f6aa5", hover_color="#185382",
            command=lambda: self.apply_preset("Iris Versicolor")
        ).pack(side="left", padx=2, expand=True, fill="x")

        ctk.CTkButton(
            presets_frame, text="Virginica", height=32, fg_color="#d9480f", hover_color="#b03808",
            command=lambda: self.apply_preset("Iris Virginica")
        ).pack(side="left", padx=(4, 0), expand=True, fill="x")

        rand_btn = ctk.CTkButton(
            parent,
            text="تجربة عينة عشوائية من البيانات",
            height=35,
            fg_color="#3b5bdb",
            hover_color="#364fc7",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self.load_random_sample
        )
        rand_btn.pack(fill="x", padx=16, pady=(10, 4))

        self.actual_sample_lbl = ctk.CTkLabel(
            parent,
            text="",
            font=ctk.CTkFont(size=11),
            text_color="#ffd43b"
        )
        self.actual_sample_lbl.pack(padx=16, pady=(2, 4))

        theme_frame = ctk.CTkFrame(parent, fg_color="transparent")
        theme_frame.pack(side="bottom", fill="x", padx=18, pady=12)

        self.theme_switch = ctk.CTkSwitch(
            theme_frame,
            text="الوضع الليلي / النهاري",
            command=self.toggle_theme
        )
        self.theme_switch.select()
        self.theme_switch.pack(side="left")

    def build_right_panel(self, parent):
        self.tabview = ctk.CTkTabview(parent, corner_radius=12)
        self.tabview.pack(fill="both", expand=True)

        self.tab_pred = self.tabview.add("التصنيف المباشر")
        self.tab_gallery = self.tabview.add("الرسومات البيانية")
        self.tab_bench = self.tabview.add("جدول المقاييس")

        self.setup_prediction_tab()
        self.setup_gallery_tab()
        self.setup_benchmarking_tab()

    def setup_prediction_tab(self):
        self.result_card = ctk.CTkFrame(
            self.tab_pred, corner_radius=12, fg_color="#1b4332", border_width=2, border_color="#2b8a3e"
        )
        self.result_card.pack(fill="x", padx=14, pady=(10, 12))

        ctk.CTkLabel(
            self.result_card,
            text="نتيجة التصنيف",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#ced4da"
        ).pack(pady=(10, 2))

        self.species_result_lbl = ctk.CTkLabel(
            self.result_card,
            text="Iris Setosa",
            font=ctk.CTkFont(size=26, weight="bold"),
            text_color="#69db7c"
        )
        self.species_result_lbl.pack(pady=(0, 3))

        self.confidence_lbl = ctk.CTkLabel(
            self.result_card,
            text="نسبة الثقة: 100.0%",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffd43b"
        )
        self.confidence_lbl.pack(pady=(0, 6))

        self.desc_lbl = ctk.CTkLabel(
            self.result_card,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#f1f3f5",
            wraplength=650
        )
        self.desc_lbl.pack(padx=20, pady=(0, 12))

        prob_box = ctk.CTkFrame(self.tab_pred, corner_radius=10)
        prob_box.pack(fill="x", padx=14, pady=(0, 12))

        ctk.CTkLabel(
            prob_box,
            text="توزيع الاحتمالات للفصائل الثلاث:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#74c0fc"
        ).pack(anchor="w", padx=15, pady=(10, 6))

        self.prob_widgets = {}
        for sp, color in [("Iris Setosa", "#2b8a3e"), ("Iris Versicolor", "#1f6aa5"), ("Iris Virginica", "#d9480f")]:
            row = ctk.CTkFrame(prob_box, fg_color="transparent")
            row.pack(fill="x", padx=15, pady=4)

            ctk.CTkLabel(row, text=sp, width=130, anchor="w", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left")
            pbar = ctk.CTkProgressBar(row, progress_color=color, height=14)
            pbar.pack(side="left", fill="x", expand=True, padx=10)
            pct_lbl = ctk.CTkLabel(row, text="0.0%", width=58, anchor="e", font=ctk.CTkFont(size=12, weight="bold"))
            pct_lbl.pack(side="right")

            self.prob_widgets[sp] = {"pbar": pbar, "pct": pct_lbl}

        consensus_box = ctk.CTkFrame(self.tab_pred, corner_radius=10)
        consensus_box.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        ctk.CTkLabel(
            consensus_box,
            text="توقعات جميع النماذج الخمسة لهذه العينة:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#ffd43b"
        ).pack(anchor="w", padx=15, pady=(10, 6))

        self.consensus_labels = {}
        grid_frame = ctk.CTkFrame(consensus_box, fg_color="transparent")
        grid_frame.pack(fill="x", padx=15, pady=4)

        for m_name in self.engine.models.keys():
            card = ctk.CTkFrame(grid_frame, fg_color="#182230", corner_radius=8)
            card.pack(fill="x", pady=3)
            ctk.CTkLabel(card, text=m_name, width=190, anchor="w",
                         font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=12, pady=5)
            vote_lbl = ctk.CTkLabel(card, text="-", font=ctk.CTkFont(size=12, weight="bold"), text_color="#63e6be")
            vote_lbl.pack(side="right", padx=12, pady=5)
            self.consensus_labels[m_name] = vote_lbl

    def setup_gallery_tab(self):
        top_bar = ctk.CTkFrame(self.tab_gallery, fg_color="transparent")
        top_bar.pack(fill="x", padx=12, pady=(8, 6))

        ctk.CTkLabel(
            top_bar,
            text="اختر الرسم البياني:",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#74c0fc"
        ).pack(side="left", padx=(4, 10))

        self.diag_var = ctk.StringVar(value=self.diagram_catalog[0][0])
        self.diag_menu = ctk.CTkOptionMenu(
            top_bar,
            variable=self.diag_var,
            values=[item[0] for item in self.diagram_catalog],
            width=360,
            command=lambda _: self.display_selected_diagram()
        )
        self.diag_menu.pack(side="left", padx=6)

        ctk.CTkButton(
            top_bar,
            text="تحديث الرسومات",
            width=130,
            fg_color="#2b8a3e",
            command=self.regenerate_diagrams
        ).pack(side="right", padx=4)

        self.canvas_frame = ctk.CTkFrame(self.tab_gallery, corner_radius=10, fg_color="#ffffff")
        self.canvas_frame.pack(fill="both", expand=True, padx=12, pady=8)

        self.gallery_img_lbl = tk.Label(self.canvas_frame, bg="#ffffff")
        self.gallery_img_lbl.pack(expand=True, fill="both", padx=8, pady=8)

        self.display_selected_diagram()

    def display_selected_diagram(self):
        selected_title = self.diag_var.get()
        filename = dict(self.diagram_catalog).get(selected_title, "model_benchmarking.png")
        img_path = os.path.join(BASE_DIR, "visualizations", filename)

        if os.path.exists(img_path):
            img = Image.open(img_path)
            img.thumbnail((720, 490), Image.Resampling.LANCZOS)
            self.current_gallery_tk = ImageTk.PhotoImage(img)
            self.gallery_img_lbl.configure(image=self.current_gallery_tk, text="")
        else:
            self.gallery_img_lbl.configure(image="", text=f"File not found: {filename}")

    def regenerate_diagrams(self):
        self.engine.generate_all_plots(os.path.join(BASE_DIR, "visualizations"))
        self.display_selected_diagram()

    def setup_benchmarking_tab(self):
        container = ctk.CTkScrollableFrame(self.tab_bench)
        container.pack(fill="both", expand=True, padx=10, pady=10)

        ctk.CTkLabel(
            container,
            text="مقارنة مقاييس الأداء للنماذج الخمسة (Test Set N=30 & 5-Fold CV)",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color="#74c0fc"
        ).pack(anchor="w", padx=10, pady=(4, 10))

        table_frame = ctk.CTkFrame(container, fg_color="#182230", corner_radius=8)
        table_frame.pack(fill="x", padx=8, pady=4)

        headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "LogLoss", "5-Fold CV"]
        cols_w = [155, 72, 72, 68, 72, 75, 68, 115]

        hdr_row = ctk.CTkFrame(table_frame, fg_color="#212f45", corner_radius=4)
        hdr_row.pack(fill="x", padx=4, pady=4)
        for h, w in zip(headers, cols_w):
            ctk.CTkLabel(hdr_row, text=h, width=w, font=ctk.CTkFont(size=11, weight="bold"),
                         text_color="#63e6be").pack(side="left", padx=2, pady=5)

        for name, m in self.engine.evaluation_results.items():
            row = ctk.CTkFrame(table_frame, fg_color="transparent")
            row.pack(fill="x", padx=4, pady=3)
            vals = [
                name,
                f"{m['accuracy']*100:.2f}%",
                f"{m['precision']*100:.2f}%",
                f"{m['recall']*100:.2f}%",
                f"{m['f1_score']*100:.2f}%",
                f"{m['roc_auc']*100:.2f}%",
                f"{m['log_loss']:.3f}",
                f"{m['cv_mean']*100:.1f}% +/- {m['cv_std']*100:.1f}%"
            ]
            for idx, (v, w) in enumerate(zip(vals, cols_w)):
                color = "#ffd43b" if idx in [1, 4, 5] else "#e9ecef"
                weight = "bold" if idx in [0, 1, 4] else "normal"
                ctk.CTkLabel(row, text=v, width=w, anchor="w" if idx == 0 else "center",
                             font=ctk.CTkFont(size=11, weight=weight), text_color=color).pack(side="left", padx=2)

        imp_box = ctk.CTkFrame(container, corner_radius=8)
        imp_box.pack(fill="x", padx=8, pady=14)

        ctk.CTkLabel(
            imp_box,
            text="نسبة تأثير وأهمية كل خاصية في التصنيف (Feature Importance):",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#ffd43b"
        ).pack(anchor="w", padx=12, pady=(10, 6))

        rf_imp = self.engine.get_feature_importances("Random Forest")
        dt_imp = self.engine.get_feature_importances("Decision Tree")
        for feat in self.engine.display_feature_names:
            txt = f"{feat:20s}  |  Random Forest: {rf_imp.get(feat,0)*100:5.1f}%  |  Decision Tree: {dt_imp.get(feat,0)*100:5.1f}%"
            ctk.CTkLabel(imp_box, text=txt, font=ctk.CTkFont(size=12, family="Consolas")).pack(anchor="w", padx=16, pady=3)

    def on_slider_change(self, key, val):
        self.sliders[key]["entry_var"].set(f"{float(val):.1f}")
        self.update_prediction()

    def on_entry_commit(self, key):
        info = self.sliders[key]
        try:
            v = float(info["entry_var"].get().strip())
            v = max(info["min"], min(info["max"], v))
        except ValueError:
            v = info["slider"].get()
        info["slider"].set(v)
        info["entry_var"].set(f"{v:.1f}")
        self.update_prediction()

    def apply_preset(self, species_name):
        vals = self.species_meta[species_name]["typical"]
        keys = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        for k, v in zip(keys, vals):
            self.sliders[k]["slider"].set(v)
            self.sliders[k]["entry_var"].set(f"{v:.1f}")
        self.actual_sample_lbl.configure(text=f"تم تحميل مثال قياسي: {species_name}")
        self.update_prediction()

    def load_random_sample(self):
        sample = self.engine.get_random_real_sample()
        for k in ["sepal_length", "sepal_width", "petal_length", "petal_width"]:
            v = sample[k]
            self.sliders[k]["slider"].set(v)
            self.sliders[k]["entry_var"].set(f"{v:.1f}")
        self.actual_sample_lbl.configure(
            text=f"عينة رقم #{sample['index']} - الفصيلة الحقيقية: {sample['actual_species']}"
        )
        self.update_prediction()

    def update_prediction(self):
        sl = self.sliders["sepal_length"]["slider"].get()
        sw = self.sliders["sepal_width"]["slider"].get()
        pl = self.sliders["petal_length"]["slider"].get()
        pw = self.sliders["petal_width"]["slider"].get()
        model_name = self.model_var.get()

        res = self.engine.predict_sample(sl, sw, pl, pw, model_name)
        sp = res["species_name"]
        conf = res["confidence"]
        meta = self.species_meta[sp]

        self.result_card.configure(fg_color=meta["bg_box"], border_color=meta["color"])
        self.species_result_lbl.configure(text=meta["title"], text_color=meta["text_highlight"])
        self.confidence_lbl.configure(text=f"نسبة الثقة: {conf:.1f}%  ({model_name})")
        self.desc_lbl.configure(text=meta["desc"])

        for idx, (sp_name, widgets) in enumerate(self.prob_widgets.items()):
            p = res["probabilities"][idx]
            widgets["pbar"].set(p)
            widgets["pct"].configure(text=f"{p*100:.1f}%")

        for m_name, vote_info in res["consensus"].items():
            v_sp = vote_info["species"]
            v_conf = vote_info["confidence"]
            v_col = self.species_meta[v_sp]["text_highlight"]
            self.consensus_labels[m_name].configure(text=f"{v_sp} ({v_conf:.1f}%)", text_color=v_col)

    def open_word_report(self):
        report_path = os.path.join(BASE_DIR, "ML_Project_Report.docx")
        if os.path.exists(report_path):
            os.startfile(report_path)

    def open_visualizations_folder(self):
        viz_dir = os.path.join(BASE_DIR, "visualizations")
        if os.path.exists(viz_dir):
            os.startfile(viz_dir)

    def toggle_theme(self):
        ctk.set_appearance_mode("Dark" if self.theme_switch.get() == 1 else "Light")


def launch_gui():
    app = IrisApp()
    app.mainloop()


def run_gui():
    launch_gui()


if __name__ == "__main__":
    launch_gui()
