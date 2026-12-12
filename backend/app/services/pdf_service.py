"""PDF prediction report generation service.

Uses ReportLab when installed; raises a clear ImportError if ReportLab is missing.
"""

from typing import Optional

try:
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    _REPORTLAB_AVAILABLE = True
except ImportError:
    _REPORTLAB_AVAILABLE = False

from ..models.prediction import Prediction
from .ml_service import LOW_CONFIDENCE_WARNING, STATISTICAL_DISCLAIMER


if _REPORTLAB_AVAILABLE:

    def generate_prediction_pdf(
        prediction: Prediction,
        patient_reference: str,
        model_name: str,
        disease_model_name: Optional[str] = None,
    ) -> bytes:
        """Render a structured clinical-style hierarchical prediction report as PDF bytes."""
        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.65 * inch,
            leftMargin=0.65 * inch,
            topMargin=0.55 * inch,
            bottomMargin=0.55 * inch,
        )
        styles = getSampleStyleSheet()
        navy = colors.HexColor("#102A43")
        teal = colors.HexColor("#0D9488")
        slate = colors.HexColor("#334155")
        light_bg = colors.HexColor("#F8FAFC")

        title_style = ParagraphStyle(
            "AGDPMTitle",
            parent=styles["Heading1"],
            fontSize=15.5,
            textColor=navy,
            spaceAfter=3,
        )
        subtitle_style = ParagraphStyle(
            "AGDPMSubtitle",
            parent=styles["Normal"],
            fontSize=9.5,
            textColor=teal,
            spaceAfter=12,
        )
        section_style = ParagraphStyle(
            "AGDPMSection",
            parent=styles["Heading2"],
            fontSize=11,
            textColor=navy,
            spaceBefore=9,
            spaceAfter=5,
        )
        body_style = ParagraphStyle(
            "AGDPMBody",
            parent=styles["Normal"],
            fontSize=9,
            textColor=slate,
            leading=12.5,
        )

        elements = [
            Paragraph("AGDPM Hierarchical Genetic Disorder &amp; Disease Report", title_style),
            Paragraph(
                "Advanced Genetic Disorder Prediction Model Empowered with Deep Learning",
                subtitle_style,
            ),
        ]

        predicted_disease = prediction.predicted_disease or "Not recorded (legacy Stage 1 record)"
        disease_conf_str = (
            f"{prediction.disease_confidence * 100:.2f}%"
            if prediction.disease_confidence is not None
            else "N/A"
        )
        stage2_model_text = (
            f"{disease_model_name or 'Disease Classifier'} (v{prediction.disease_model_version or prediction.model_version})"
            if prediction.disease_prediction_basis == "stage2_classifier"
            else (
                "Dataset Subclass Label (Sole Multifactorial Class)"
                if prediction.disease_prediction_basis == "dataset_single_subclass"
                else "N/A"
            )
        )

        summary_rows = [
            ["Prediction ID", f"#{prediction.id}", "Patient Reference", patient_reference],
            [
                "Prediction Date",
                prediction.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                "Stage 1 Model",
                f"{model_name} (v{prediction.model_version})",
            ],
            [
                "Genetic Classification",
                prediction.predicted_disorder,
                "Classification Confidence",
                f"{prediction.confidence_score * 100:.2f}%",
            ],
            [
                "Specific Predicted Disease",
                predicted_disease,
                "Disease Confidence",
                disease_conf_str,
            ],
            [
                "Stage 2 Disease Basis",
                stage2_model_text,
                "Model Version",
                f"v{prediction.disease_model_version or prediction.model_version}",
            ],
        ]
        summary_table = Table(
            summary_rows,
            colWidths=[1.45 * inch, 2.05 * inch, 1.5 * inch, 2.1 * inch],
        )
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), light_bg),
                    ("BACKGROUND", (2, 0), (2, -1), light_bg),
                    ("TEXTCOLOR", (0, 0), (-1, -1), slate),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5.5),
                ]
            )
        )
        elements.append(summary_table)
        elements.append(Spacer(1, 8))

        is_low_conf = prediction.confidence_score < 0.80 or (
            prediction.disease_prediction_basis == "stage2_classifier"
            and prediction.disease_confidence is not None
            and prediction.disease_confidence < 0.80
        )
        if is_low_conf:
            elements.append(
                Paragraph(f"<b>Confidence Notice:</b> {LOW_CONFIDENCE_WARNING}", body_style)
            )
            elements.append(Spacer(1, 6))

        # Stage 1 Probabilities
        elements.append(Paragraph("Stage 1: Genetic Classification Probability Distribution", section_style))
        prob_rows = [["Genetic Disorder Classification", "Predicted Probability"]]
        for label, prob in prediction.class_probabilities.items():
            prob_rows.append([label, f"{float(prob) * 100:.2f}%"])
        prob_table = Table(prob_rows, colWidths=[4.5 * inch, 2.6 * inch])
        prob_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5.5),
                ]
            )
        )
        elements.append(prob_table)
        elements.append(Spacer(1, 8))

        # Stage 2 Probabilities
        elements.append(Paragraph("Stage 2: Specific Disease Probability Distribution", section_style))
        if prediction.disease_probabilities:
            d_prob_rows = [["Specific Disease Subclass", "Conditional Probability"]]
            for label, prob in sorted(
                prediction.disease_probabilities.items(),
                key=lambda item: float(item[1]),
                reverse=True,
            ):
                d_prob_rows.append([label, f"{float(prob) * 100:.2f}%"])
            d_prob_table = Table(d_prob_rows, colWidths=[4.5 * inch, 2.6 * inch])
            d_prob_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), teal),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("PADDING", (0, 0), (-1, -1), 5.5),
                    ]
                )
            )
            elements.append(d_prob_table)
            if prediction.disease_prediction_basis == "dataset_single_subclass":
                elements.append(Spacer(1, 4))
                elements.append(
                    Paragraph(
                        "<i>Note: In the training dataset, Breast Cancer is the sole subclass represented under Multifactorial genetic disorder (205/205 records).</i>",
                        body_style,
                    )
                )
        else:
            elements.append(
                Paragraph("Disease-level probabilities were not stored for this legacy prediction record.", body_style)
            )
        elements.append(Spacer(1, 8))

        # Patient Input Summary
        elements.append(Paragraph("Patient Clinical &amp; Marker Input Summary (12 Features)", section_style))
        feature_rows = [["Feature", "Value", "Feature", "Value"]]
        items = list(prediction.input_features.items())
        for i in range(0, len(items), 2):
            k1, v1 = items[i]
            if i + 1 < len(items):
                k2, v2 = items[i + 1]
            else:
                k2, v2 = "", ""
            feature_rows.append([str(k1), str(v1), str(k2), str(v2)])

        feat_table = Table(feature_rows, colWidths=[1.9 * inch, 1.65 * inch, 1.9 * inch, 1.65 * inch])
        feat_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 4.5),
                ]
            )
        )
        elements.append(feat_table)
        elements.append(Spacer(1, 10))

        elements.append(Paragraph(f"<b>Medical Disclaimer:</b> {STATISTICAL_DISCLAIMER}", body_style))

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()

else:

    def generate_prediction_pdf(
        prediction: Prediction,
        patient_reference: str,
        model_name: str,
        disease_model_name: Optional[str] = None,
    ) -> bytes:
        """Raise a clear dependency error when ReportLab is not installed."""
        raise ImportError(
            "ReportLab is required for PDF report generation. Install it via 'pip install reportlab'."
        )
