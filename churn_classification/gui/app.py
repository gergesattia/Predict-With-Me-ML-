import os
import pickle
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd


def resolve_artifact_path(filename):
    """Locate a saved model artifact relative to the script or project root."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "..", "Model", filename),
        os.path.join(base_dir, "..", "models", filename),
        os.path.join(base_dir, filename),
        os.path.join("models", filename),
        os.path.join("Final_Submission", "Model", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Could not find required model file: {filename}")


def load_artifacts():
    """Load the pre-trained best model pipeline and expected feature columns."""
    model_path = resolve_artifact_path("best_model.pkl")
    cols_path = resolve_artifact_path("feature_columns.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(cols_path, "rb") as f:
        feature_columns = pickle.load(f)
    return model, feature_columns


def validate_and_parse_inputs(raw_values):
    """Validate user inputs and convert numeric fields safely."""
    errors = []

    tenure_str = str(raw_values.get("tenure", "")).strip()
    if not tenure_str:
        errors.append("Tenure (months) is required.")
        tenure = 0
    else:
        try:
            tenure_float = float(tenure_str)
            if not tenure_float.is_integer() or tenure_float < 0 or tenure_float > 120:
                errors.append("Tenure must be a whole number between 0 and 120 months.")
            tenure = int(tenure_float)
        except ValueError:
            errors.append("Tenure must be a valid integer.")
            tenure = 0

    mc_str = str(raw_values.get("MonthlyCharges", "")).strip()
    if not mc_str:
        errors.append("Monthly Charges is required.")
        monthly_charges = 0.0
    else:
        try:
            monthly_charges = float(mc_str)
            if monthly_charges < 0 or monthly_charges > 500:
                errors.append("Monthly Charges must be between 0 and 500.")
        except ValueError:
            errors.append("Monthly Charges must be a valid number.")
            monthly_charges = 0.0

    tc_str = str(raw_values.get("TotalCharges", "")).strip()
    if not tc_str:
        errors.append("Total Charges is required.")
        total_charges = 0.0
    else:
        try:
            total_charges = float(tc_str)
            if total_charges < 0 or total_charges > 20000:
                errors.append("Total Charges must be between 0 and 20000.")
        except ValueError:
            errors.append("Total Charges must be a valid number.")
            total_charges = 0.0

    if errors:
        raise ValueError("\n".join(errors))

    parsed = dict(raw_values)
    parsed["tenure"] = tenure
    parsed["MonthlyCharges"] = monthly_charges
    parsed["TotalCharges"] = total_charges
    parsed["SeniorCitizen"] = 1 if str(raw_values["SeniorCitizen"]).startswith("Yes") else 0
    return parsed


def preprocess_input(parsed_values, feature_columns):
    """Apply the exact one-hot encoding and column alignment used during training."""
    row = {col: 0 for col in feature_columns}
    row["SeniorCitizen"] = parsed_values["SeniorCitizen"]
    row["tenure"] = parsed_values["tenure"]
    row["MonthlyCharges"] = parsed_values["MonthlyCharges"]
    row["TotalCharges"] = parsed_values["TotalCharges"]

    categorical_fields = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]
    for field in categorical_fields:
        dummy_col = f"{field}_{parsed_values[field]}"
        if dummy_col in row:
            row[dummy_col] = 1

    return pd.DataFrame([row], columns=feature_columns)


def predict_customer_churn(raw_values, model, feature_columns):
    """Validate inputs, preprocess them, and return predicted class and probability."""
    parsed = validate_and_parse_inputs(raw_values)
    features_df = preprocess_input(parsed, feature_columns)
    pred_class = int(model.predict(features_df)[0])
    churn_prob = float(model.predict_proba(features_df)[0][1])
    return pred_class, churn_prob


class ChurnPredictorApp:
    # Modern light-dashboard palette
    BG_APP = "#eef2f7"
    BG_CARD = "#ffffff"
    BG_HEADER = "#0f2942"
    ACCENT_BLUE = "#2563eb"
    ACCENT_TEAL = "#0d9488"
    BORDER = "#cbd5e1"
    TEXT_DARK = "#0f172a"
    TEXT_MUTED = "#475569"

    def __init__(self, root):
        self.root = root
        self.root.title("Telco Customer Churn Predictor")
        self.root.resizable(False, False)
        self.root.configure(bg=self.BG_APP)

        try:
            self.model, self.feature_columns = load_artifacts()
        except Exception as exc:
            messagebox.showerror("Model Load Error", str(exc))
            self.root.destroy()
            return

        self.vars = {}
        self.defaults = {}
        self._configure_styles()
        self._build_ui()

    def _configure_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Modern.TCombobox",
            fieldbackground="#f8fafc",
            background="#e2e8f0",
            foreground=self.TEXT_DARK,
            bordercolor="#cbd5e1",
            padding=4,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Modern.TEntry",
            fieldbackground="#f8fafc",
            foreground=self.TEXT_DARK,
            bordercolor="#cbd5e1",
            padding=5,
            font=("Segoe UI", 9),
        )

    def _build_ui(self):
        # Top Header Banner
        header = tk.Frame(self.root, bg=self.BG_HEADER, padx=22, pady=14)
        header.pack(fill="x")

        title_row = tk.Frame(header, bg=self.BG_HEADER)
        title_row.pack(fill="x")

        tk.Label(
            title_row,
            text="Telco Customer Churn Predictor",
            font=("Segoe UI", 17, "bold"),
            fg="#ffffff",
            bg=self.BG_HEADER,
        ).pack(side="left")

        badge = tk.Label(
            title_row,
            text="  Best Model: KNN (k=15)  |  best_model.pkl  ",
            font=("Segoe UI", 8, "bold"),
            fg="#e0f2fe",
            bg="#1d4ed8",
            padx=8,
            pady=3,
        )
        badge.pack(side="right", pady=2)

        tk.Label(
            header,
            text="Enter subscriber account details and subscribed services to predict churn risk in real time.",
            font=("Segoe UI", 9),
            fg="#cbd5e1",
            bg=self.BG_HEADER,
        ).pack(anchor="w", pady=(3, 0))

        # Main Two-Column Card Area
        main_frame = tk.Frame(self.root, bg=self.BG_APP, padx=18, pady=14)
        main_frame.pack(fill="both", expand=True)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)

        left_card = self._create_card(
            main_frame, 0, "Customer & Account Details (10 Features)", self.ACCENT_BLUE, padx=(0, 8)
        )
        right_card = self._create_card(
            main_frame, 1, "Subscribed Services (9 Features)", self.ACCENT_TEAL, padx=(8, 0)
        )

        left_specs = [
            ("gender", "Gender", "combo", ["Female", "Male"], "Female"),
            ("SeniorCitizen", "Senior Citizen", "combo", ["No (0)", "Yes (1)"], "No (0)"),
            ("Partner", "Has Partner", "combo", ["No", "Yes"], "No"),
            ("Dependents", "Has Dependents", "combo", ["No", "Yes"], "No"),
            ("tenure", "Tenure (0 - 120 months)", "entry", None, "12"),
            ("Contract", "Contract Type", "combo", ["Month-to-month", "One year", "Two year"], "Month-to-month"),
            ("PaperlessBilling", "Paperless Billing", "combo", ["Yes", "No"], "Yes"),
            ("PaymentMethod", "Payment Method", "combo", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ], "Electronic check"),
            ("MonthlyCharges", "Monthly Charges ($0 - $500)", "entry", None, "75.50"),
            ("TotalCharges", "Total Charges ($0 - $20000)", "entry", None, "900.00"),
        ]

        right_specs = [
            ("PhoneService", "Phone Service", "combo", ["Yes", "No"], "Yes"),
            ("MultipleLines", "Multiple Lines", "combo", ["No", "Yes"], "No"),
            ("InternetService", "Internet Service", "combo", ["Fiber optic", "DSL", "No"], "Fiber optic"),
            ("OnlineSecurity", "Online Security", "combo", ["No", "Yes"], "No"),
            ("OnlineBackup", "Online Backup", "combo", ["No", "Yes"], "No"),
            ("DeviceProtection", "Device Protection", "combo", ["No", "Yes"], "No"),
            ("TechSupport", "Tech Support", "combo", ["No", "Yes"], "No"),
            ("StreamingTV", "Streaming TV", "combo", ["No", "Yes"], "Yes"),
            ("StreamingMovies", "Streaming Movies", "combo", ["No", "Yes"], "Yes"),
        ]

        self._populate_fields(left_card, left_specs)
        self._populate_fields(right_card, right_specs)

        # Action Toolbar
        action_bar = tk.Frame(self.root, bg=self.BG_APP, padx=18)
        action_bar.pack(fill="x", pady=(0, 10))

        self.predict_btn = tk.Button(
            action_bar, text="Predict Churn Risk", command=self.on_predict,
            font=("Segoe UI", 10, "bold"), bg=self.ACCENT_BLUE, fg="white",
            activebackground="#1d4ed8", activeforeground="white",
            padx=22, pady=8, relief="flat", cursor="hand2"
        )
        self.predict_btn.pack(side="left")

        self.reset_btn = tk.Button(
            action_bar, text="Reset Defaults", command=self.on_reset,
            font=("Segoe UI", 9, "bold"), bg="#e2e8f0", fg=self.TEXT_DARK,
            activebackground="#cbd5e1", padx=14, pady=8, relief="flat", cursor="hand2"
        )
        self.reset_btn.pack(side="left", padx=(8, 0))

        # Quick demo preset buttons for fast live testing
        tk.Button(
            action_bar, text="Sample: Loyal", command=self.load_loyal_sample,
            font=("Segoe UI", 9), bg="#dcfce7", fg="#166534",
            activebackground="#bbf7d0", padx=12, pady=8, relief="flat", cursor="hand2"
        ).pack(side="right")

        tk.Button(
            action_bar, text="Sample: High Risk", command=self.load_high_risk_sample,
            font=("Segoe UI", 9), bg="#fee2e2", fg="#991b1b",
            activebackground="#fecaca", padx=12, pady=8, relief="flat", cursor="hand2"
        ).pack(side="right", padx=(0, 8))

        # Result Dashboard Card
        self.result_card = tk.Frame(
            self.root, bg=self.BG_CARD, highlightbackground=self.BORDER,
            highlightthickness=1, padx=18, pady=12
        )
        self.result_card.pack(fill="x", padx=18, pady=(0, 16))

        top_res = tk.Frame(self.result_card, bg=self.BG_CARD)
        top_res.pack(fill="x")

        self.status_badge = tk.Label(
            top_res, text="READY", font=("Segoe UI", 8, "bold"),
            bg="#e2e8f0", fg="#334155", padx=10, pady=3
        )
        self.status_badge.pack(side="left")

        self.result_label = tk.Label(
            top_res,
            text="Enter customer features above and click 'Predict Churn Risk'.",
            font=("Segoe UI", 11, "bold"),
            fg=self.TEXT_DARK,
            bg=self.BG_CARD,
        )
        self.result_label.pack(side="left", padx=(10, 0))

        self.prob_label = tk.Label(
            self.result_card,
            text="Churn Probability: --   |   Retention Probability: --",
            font=("Segoe UI", 9),
            fg=self.TEXT_MUTED,
            bg=self.BG_CARD,
            anchor="w",
        )
        self.prob_label.pack(fill="x", pady=(8, 4))

        self.bar_canvas = tk.Canvas(
            self.result_card, height=14, bg="#e2e8f0", highlightthickness=0
        )
        self.bar_canvas.pack(fill="x")

    def _create_card(self, parent, col, title, accent_color, padx):
        outer = tk.Frame(
            parent, bg=self.BG_CARD, highlightbackground=self.BORDER, highlightthickness=1
        )
        outer.grid(row=0, column=col, sticky="nsew", padx=padx)

        stripe = tk.Frame(outer, bg=accent_color, height=4)
        stripe.pack(fill="x")

        tk.Label(
            outer, text=title, font=("Segoe UI", 10, "bold"),
            bg=self.BG_CARD, fg=self.TEXT_DARK, anchor="w", padx=14, pady=8
        ).pack(fill="x")

        tk.Frame(outer, bg="#e2e8f0", height=1).pack(fill="x", padx=12)

        body = tk.Frame(outer, bg=self.BG_CARD, padx=14, pady=8)
        body.pack(fill="both", expand=True)
        return body

    def _populate_fields(self, parent, specs):
        for r, (key, label_text, kind, options, default) in enumerate(specs):
            self.defaults[key] = default
            tk.Label(
                parent, text=label_text, font=("Segoe UI", 9),
                bg=self.BG_CARD, fg=self.TEXT_MUTED, anchor="w"
            ).grid(row=r, column=0, sticky="w", pady=5, padx=(0, 12))

            var = tk.StringVar(value=default)
            self.vars[key] = var
            if kind == "combo":
                widget = ttk.Combobox(
                    parent, textvariable=var, values=options,
                    state="readonly", width=24, style="Modern.TCombobox"
                )
            else:
                widget = ttk.Entry(
                    parent, textvariable=var, width=27, style="Modern.TEntry"
                )
            widget.grid(row=r, column=1, sticky="e", pady=5)
        parent.columnconfigure(0, weight=1)

    def _draw_prob_bar(self, churn_prob, fill_color):
        self.bar_canvas.update_idletasks()
        width = max(self.bar_canvas.winfo_width(), 780)
        self.bar_canvas.delete("all")
        self.bar_canvas.create_rectangle(0, 0, width, 14, fill="#e2e8f0", outline="")
        fill_w = max(0, min(width, int(width * churn_prob)))
        if fill_w > 0:
            self.bar_canvas.create_rectangle(0, 0, fill_w, 14, fill=fill_color, outline="")

    def on_predict(self):
        raw_values = {k: v.get() for k, v in self.vars.items()}
        try:
            pred_class, churn_prob = predict_customer_churn(raw_values, self.model, self.feature_columns)
        except ValueError as err:
            self.status_badge.config(text="INPUT ERROR", bg="#fee2e2", fg="#991b1b")
            self.result_label.config(text="Invalid Input — Please correct the fields.", fg="#991b1b")
            self.prob_label.config(text="Churn Probability: --   |   Retention Probability: --")
            self._draw_prob_bar(0.0, "#cbd5e1")
            messagebox.showerror("Input Validation Error", str(err))
            return
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            return

        if pred_class == 1:
            self.status_badge.config(text="HIGH RISK", bg="#fee2e2", fg="#b91c1c")
            self.result_label.config(text="Predicted Class: Churn (Yes — Likely to Leave)", fg="#b91c1c")
            self._draw_prob_bar(churn_prob, "#dc2626")
        else:
            self.status_badge.config(text="LOW RISK", bg="#dcfce7", fg="#15803d")
            self.result_label.config(text="Predicted Class: No Churn (No — Likely to Stay)", fg="#15803d")
            self._draw_prob_bar(churn_prob, "#16a34a")

        self.prob_label.config(
            text=f"Estimated Churn Probability: {churn_prob * 100:.2f}%   |   Retention Probability: {(1 - churn_prob) * 100:.2f}%"
        )

    def load_high_risk_sample(self):
        sample = {
            "gender": "Female", "SeniorCitizen": "No (0)", "Partner": "No", "Dependents": "No",
            "tenure": "1", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "MonthlyCharges": "89.50", "TotalCharges": "89.50",
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        }
        for k, val in sample.items():
            self.vars[k].set(val)
        self.on_predict()

    def load_loyal_sample(self):
        sample = {
            "gender": "Female", "SeniorCitizen": "No (0)", "Partner": "Yes", "Dependents": "Yes",
            "tenure": "68", "Contract": "Two year", "PaperlessBilling": "No",
            "PaymentMethod": "Bank transfer (automatic)", "MonthlyCharges": "55.20", "TotalCharges": "3750.00",
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
            "OnlineSecurity": "Yes", "OnlineBackup": "Yes", "DeviceProtection": "Yes",
            "TechSupport": "Yes", "StreamingTV": "No", "StreamingMovies": "No",
        }
        for k, val in sample.items():
            self.vars[k].set(val)
        self.on_predict()

    def on_reset(self):
        for k, default in self.defaults.items():
            self.vars[k].set(default)
        self.status_badge.config(text="READY", bg="#e2e8f0", fg="#334155")
        self.result_label.config(
            text="Enter customer features above and click 'Predict Churn Risk'.",
            fg=self.TEXT_DARK,
        )
        self.prob_label.config(text="Churn Probability: --   |   Retention Probability: --")
        self._draw_prob_bar(0.0, "#cbd5e1")


def main():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    ChurnPredictorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
