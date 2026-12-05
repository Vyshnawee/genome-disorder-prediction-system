"""PDF prediction report generation service.
If the 'reportlab' package is installed, a full PDF is generated.
If not, a clear DependencyError is raised when the function is called.
"""

# Standard imports needed for both implementations
from typing import Any

# Conditional import of ReportLab
try:
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    _REPORTLAB_AVAILABLE = True
except Exception:  # noqa: BLE001 – any import error means ReportLab unavailable
    _REPORTLAB_AVAILABLE = False

# Local imports (always available)
from ..models.prediction import Prediction
from .ml_service import LOW_CONFIDENCE_WARNING, STATISTICAL_DISCLAIMER

if _REPORTLAB_AVAILABLE:
    def generate_prediction_pdf(prediction: Prediction, patient_reference: str, model_name: str) -> bytes:
        """Render a structured clinical‑style PDF report.
        Returns the PDF as a bytes object.
        """
        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            rightMargin=0.65 * inch,
            leftMargin=0.65 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
        )
        styles = getSampleStyleSheet()
        navy = colors.HexColor("#102A43")
        teal = colors.HexColor("#0D9488")
        slate = colors.HexColor("#334155")
        light_bg = colors.HexColor("#F8FAFC")

        title_style = ParagraphStyle(
            "AGDPMTitle",
            parent=styles["Heading1"],
            fontSize=16,
            textColor=navy,
            spaceAfter=4,
        )
        subtitle_style = ParagraphStyle(
            "AGDPMSubtitle",
            parent=styles["Normal"],
            fontSize=9.5,
            textColor=teal,
            spaceAfter=14,
        )
        section_style = ParagraphStyle(
            "AGDPMSection",
            parent=styles["Heading2"],
            fontSize=11.5,
            textColor=navy,
            spaceBefore=10,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "AGDPMBody",
            parent=styles["Normal"],
            fontSize=9.5,
            textColor=slate,
            leading=13,
        )

        elements = [
            Paragraph("AGDPM Genetic Disorder Prediction Report", title_style),
            Paragraph(
                "Advanced Genetic Disorder Prediction Model Empowered with Deep Learning",
                subtitle_style,
            ),
        ]

        summary_rows = [
            ["Prediction ID", f"#{prediction.id}", "Patient Reference", patient_reference],
            ["Prediction Date", prediction.created_at.strftime("%Y-%m-%d %H:%M UTC"), "Model Version", f"{model_name} (v{prediction.model_version})"],
            ["Predicted Category", prediction.predicted_disorder, "Confidence Score", f"{prediction.confidence_score * 100:.2f}%"],
        ]
        summary_table = Table(summary_rows, colWidths=[1.35 * inch, 2.05 * inch, 1.35 * inch, 2.35 * inch])
        summary_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, -1), light_bg),
                    ("BACKGROUND", (2, 0), (2, -1), light_bg),
                    ("TEXTCOLOR", (0, 0), (-1, -1), slate),
                    ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                    ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(summary_table)
        elements.append(Spacer(1, 10))

        if prediction.confidence_score < 0.80:
            elements.append(
                Paragraph(f"<b>Confidence Notice:</b> {LOW_CONFIDENCE_WARNING}", body_style)
            )
            elements.append(Spacer(1, 8))

        elements.append(Paragraph("Class Probability Distribution", section_style))
        prob_rows = [["Disorder Category", "Predicted Probability"]]
        for label, prob in prediction.class_probabilities.items():
            prob_rows.append([label, f"{float(prob) * 100:.2f}%"])
        prob_table = Table(prob_rows, colWidths=[4.5 * inch, 2.6 * inch])
        prob_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(prob_table)
        elements.append(Spacer(1, 10))

        elements.append(Paragraph("Patient Clinical & Marker Input Summary", section_style))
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
                    ("BACKGROUND", (0, 0), (-1, 0), teal),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(feat_table)
        elements.append(Spacer(1, 14))

        elements.append(Paragraph(f"<b>Important Notice:</b> {STATISTICAL_DISCLAIMER}", body_style))

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()
else:
    def generate_prediction_pdf(*_args: Any, **_kwargs: Any) -> bytes:
        """Placeholder when ReportLab is not installed.
        Raises a clear error to indicate the missing optional dependency.
        """
        raise ImportError(
            "ReportLab is required for PDF generation. Install it via 'pip install reportlab' or ensure it is available in the environment."
        )
