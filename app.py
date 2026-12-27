
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from io import BytesIO
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, Image as PDFImage
)

st.set_page_config(
    page_title="BeamLab | Structural Analysis",
    page_icon="🏗️",
    layout="wide"
)

# =====================================================
# DESIGN
# =====================================================

st.markdown("""
<style>
.block-container {padding-top:1.5rem; max-width:1450px;}
.hero {
    padding:1.5rem;
    border-radius:18px;
    background:linear-gradient(115deg,#10243a,#174d67);
    color:white;
    margin-bottom:1.2rem;
}
.hero h1 {font-size:2.3rem; margin:0;}
.hero p {color:#d7e8f1;}
</style>

<div class="hero">
<h1>🏗️ BeamLab</h1>
<p>Interactive Structural Engineering Analysis Platform</p>
</div>
""", unsafe_allow_html=True)

st.caption(
    "Beam analysis | Support reactions | SFD | BMD | Deflection"
)

# =====================================================
# FINITE ELEMENT ANALYSIS ENGINE
# =====================================================

def shape_functions(xi, length):
    return np.array([
        1 - 3*xi**2 + 2*xi**3,
        length*(xi - 2*xi**2 + xi**3),
        3*xi**2 - 2*xi**3,
        length*(-xi**2 + xi**3)
    ])


def element_stiffness(EI, length):
    return EI / length**3 * np.array([
        [12, 6*length, -12, 6*length],
        [6*length, 4*length**2, -6*length, 2*length**2],
        [-12, -6*length, 12, -6*length],
        [6*length, 2*length**2, -6*length, 4*length**2]
    ])


def solve_beam(
    L, EI, left_support, right_support,
    point_loads, moments, distributed_loads,
    refinement
):

    breaks = [0.0, L]

    for load in point_loads + moments:
        breaks.append(float(load["x"]))

    for load in distributed_loads:
        breaks.extend([
            float(load["x1"]),
            float(load["x2"])
        ])

    breaks = sorted(set(round(x, 10) for x in breaks))

    nodes = [breaks[0]]

    for a, b in zip(breaks[:-1], breaks[1:]):
        for j in range(1, refinement + 1):
            nodes.append(a + (b-a)*j/refinement)

    nodes = np.array(nodes)
    n = len(nodes)
    ndof = 2*n

    K = np.zeros((ndof, ndof))
    F = np.zeros(ndof)

    # Point loads
    for load in point_loads:
        i = np.argmin(abs(nodes-load["x"]))
        F[2*i] -= load["P"]

    # Applied moments: clockwise positive in user input
    for load in moments:
        i = np.argmin(abs(nodes-load["x"]))
        F[2*i+1] -= load["M"]

    # Distributed loads
    gp, gw = np.polynomial.legendre.leggauss(4)

    for e in range(n-1):

        x1 = nodes[e]
        x2 = nodes[e+1]
        Le = x2-x1

        dofs = [
            2*e, 2*e+1,
            2*(e+1), 2*(e+1)+1
        ]

        ke = element_stiffness(EI, Le)
        fe = np.zeros(4)

        for load in distributed_loads:

            a = load["x1"]
            b = load["x2"]

            left = max(x1, a)
            right = min(x2, b)

            if right <= left:
                continue

            q1 = load["q1"]
            q2 = load["q2"]

            for z, wt in zip(gp, gw):

                x = (left+right)/2 + z*(right-left)/2

                ratio = (x-a)/(b-a)
                q = q1 + (q2-q1)*ratio

                xi = (x-x1)/Le
                N = shape_functions(xi, Le)

                fe += N*(-q)*wt*(right-left)/2

        K[np.ix_(dofs, dofs)] += ke
        F[dofs] += fe

    # Boundary conditions
    restrained = []

    for node, support in [
        (0, left_support),
        (n-1, right_support)
    ]:

        if support in ["Pin", "Roller", "Fixed"]:
            restrained.append(2*node)

        if support == "Fixed":
            restrained.append(2*node+1)

    restrained = sorted(set(restrained))

    free = [
        i for i in range(ndof)
        if i not in restrained
    ]

    d = np.zeros(ndof)

    try:
        d[free] = np.linalg.solve(
            K[np.ix_(free, free)],
            F[free]
        )
    except np.linalg.LinAlgError:
        raise ValueError(
            "Unstable beam configuration. Check supports."
        )

    reactions = K @ d - F

    # Generate diagrams
    xplot = np.linspace(
        0, L, max(501, (n-1)*30+1)
    )

    V = []
    M = []
    deflection = []

    Rv = reactions[0]
    Rm = reactions[1] if left_support == "Fixed" else 0

    for x in xplot:

        shear = Rv
        moment = -Rm + Rv*x

        # Point forces
        for load in point_loads:

            a = load["x"]
            P = load["P"]

            if x >= a-1e-10:
                shear -= P
                moment -= P*(x-a)

        # Applied couples
        for load in moments:

            a = load["x"]
            C = -load["M"]

            if x >= a-1e-10:
                moment -= C

        # Distributed loads
        for load in distributed_loads:

            a = load["x1"]
            b = load["x2"]

            q1 = load["q1"]
            q2 = load["q2"]

            end = min(x, b)

            if end > a:

                length = end-a
                slope = (q2-q1)/(b-a)

                total_load = (
                    q1*length
                    + 0.5*slope*length**2
                )

                first_moment = (
                    q1*((x-a)*length - 0.5*length**2)
                    + slope*(
                        0.5*(x-a)*length**2
                        - length**3/3
                    )
                )

                shear -= total_load
                moment -= first_moment

        V.append(shear)
        M.append(moment)

        # Deflection using cubic Hermite interpolation
        e = min(
            max(np.searchsorted(nodes, x, side="right")-1, 0),
            n-2
        )

        Le = nodes[e+1]-nodes[e]
        xi = np.clip((x-nodes[e])/Le, 0, 1)

        N = shape_functions(xi, Le)

        de = d[
            [2*e, 2*e+1, 2*(e+1), 2*(e+1)+1]
        ]

        deflection.append(float(N @ de))

    return (
        nodes, d, reactions,
        xplot, np.array(V),
        np.array(M), np.array(deflection)
    )


# =====================================================
# GRAPH FUNCTION
# =====================================================

def make_graph(x, y, title, ylabel):

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=y,
        mode="lines",
        line=dict(width=3),
        name=title,
        hovertemplate="x = %{x:.3f} m<br>Value = %{y:.3f}<extra></extra>"
    ))

    fig.add_hline(y=0, line_color="gray")

    fig.update_layout(
        title=title,
        xaxis_title="Beam length (m)",
        yaxis_title=ylabel,
        template="plotly_dark",
        height=380,
        hovermode="x unified"
    )

    return fig


# =====================================================
# PDF REPORT GENERATOR
# =====================================================

def create_pdf_report(
    L, EI, left_support, right_support,
    point_loads, moments, distributed_loads,
    reaction_table, summary, x, V, M, y
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18*mm,
        leftMargin=18*mm,
        topMargin=16*mm,
        bottomMargin=16*mm
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="BeamLabTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#174d67"),
        spaceAfter=8
    ))

    story = [
        Paragraph(
            "BeamLab - Structural Analysis Report",
            styles["BeamLabTitle"]
        ),
        Paragraph(
            "Interactive Structural Engineering Analysis Platform",
            styles["Normal"]
        ),
        Spacer(1, 8*mm),
        Paragraph("1. Beam configuration", styles["Heading2"])
    ]

    def add_table(data):

        table = Table(
            data,
            repeatRows=1,
            hAlign="LEFT"
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#174d67")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#eef4f7")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 5)
        ]))

        return table

    settings_data = [
        ["Parameter", "Value"],
        ["Beam length", f"{L:.3f} m"],
        ["Flexural rigidity (EI)", f"{EI:.3f} kN.m2"],
        ["Left support", str(left_support)],
        ["Right support", str(right_support)]
    ]

    story.append(add_table(settings_data))
    story.append(Spacer(1, 5*mm))

    # Loading
    story.append(
        Paragraph("2. Applied loading", styles["Heading2"])
    )

    point_data = [
        ["Point load (kN)", "Position (m)"]
    ]

    point_data += [
        [f'{v["P"]:.3f}', f'{v["x"]:.3f}']
        for v in point_loads
    ]

    if not point_loads:
        point_data.append(["None", "-"])

    story.append(
        Paragraph("Point loads", styles["Heading3"])
    )
    story.append(add_table(point_data))
    story.append(Spacer(1, 3*mm))

    moment_data = [
        ["Applied moment (kN.m)", "Position (m)"]
    ]

    moment_data += [
        [f'{v["M"]:.3f}', f'{v["x"]:.3f}']
        for v in moments
    ]

    if not moments:
        moment_data.append(["None", "-"])

    story.append(
        Paragraph(
            "Applied moments (clockwise positive input)",
            styles["Heading3"]
        )
    )
    story.append(add_table(moment_data))
    story.append(Spacer(1, 3*mm))

    dist_data = [
        ["Start (m)", "End (m)", "q1 (kN/m)", "q2 (kN/m)"]
    ]

    dist_data += [
        [
            f'{v["x1"]:.3f}',
            f'{v["x2"]:.3f}',
            f'{v["q1"]:.3f}',
            f'{v["q2"]:.3f}'
        ]
        for v in distributed_loads
    ]

    if not distributed_loads:
        dist_data.append(["None", "-", "-", "-"])

    story.append(
        Paragraph("Distributed loads", styles["Heading3"])
    )
    story.append(add_table(dist_data))
    story.append(Spacer(1, 5*mm))

    # Reactions
    story.append(
        Paragraph("3. Support reactions", styles["Heading2"])
    )

    reaction_data = [list(reaction_table.columns)]

    for row in reaction_table.itertuples(index=False, name=None):
        reaction_data.append([
            str(row[0]),
            str(row[1]),
            f"{row[2]:.3f}",
            f"{row[3]:.3f}"
        ])

    story.append(add_table(reaction_data))
    story.append(Spacer(1, 5*mm))

    # Critical results
    story.append(
        Paragraph("4. Critical results", styles["Heading2"])
    )

    summary_data = [list(summary.columns)]

    for row in summary.itertuples(index=False, name=None):
        summary_data.append([
            str(row[0]),
            f"{row[1]:.4f}",
            f"{row[2]:.4f}",
            str(row[3])
        ])

    story.append(add_table(summary_data))
    story.append(Spacer(1, 5*mm))

    # Diagrams
    story.append(
        Paragraph("5. Analysis diagrams", styles["Heading2"])
    )

    plot_specs = [
        (V, "Shear Force Diagram", "Shear force (kN)"),
        (M, "Bending Moment Diagram", "Bending moment (kN.m)"),
        (y*1000, "Deflection Diagram", "Deflection (mm)")
    ]

    for values, title, ylabel in plot_specs:

        fig, ax = plt.subplots(figsize=(7.0, 2.6))

        ax.plot(x, values, linewidth=1.8)
        ax.axhline(0, linewidth=0.8)

        ax.set_title(title)
        ax.set_xlabel("Beam length (m)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        image_buffer = BytesIO()

        fig.savefig(
            image_buffer,
            format="png",
            dpi=150
        )

        plt.close(fig)

        image_buffer.seek(0)

        story.append(
            PDFImage(
                image_buffer,
                width=170*mm,
                height=63*mm
            )
        )

        story.append(Spacer(1, 3*mm))

    story.append(Spacer(1, 4*mm))

    story.append(
        Paragraph(
            "Assumptions and limitations: This report uses the BeamLab "
            "educational analysis implementation based on linear-elastic "
            "Euler-Bernoulli beam theory, constant EI and small deflections. "
            "Results require independent verification before use in "
            "engineering design or construction.",
            styles["BodyText"]
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("⚙️ Beam configuration")

    L = st.number_input(
        "Beam length (m)",
        min_value=0.1,
        value=6.0,
        step=0.5
    )

    EI = st.number_input(
        "Flexural rigidity EI (kN·m²)",
        min_value=0.001,
        value=20000.0
    )

    st.divider()

    st.subheader("Support conditions")

    left_support = st.selectbox(
        "Left support A",
        ["Pin", "Roller", "Fixed", "Free"]
    )

    right_support = st.selectbox(
        "Right support B",
        ["Roller", "Pin", "Fixed", "Free"]
    )

    refinement = st.slider(
        "Mesh refinement",
        2, 30, 8
    )


# =====================================================
# LOAD INPUTS
# =====================================================

st.header("📐 Load configuration")

st.info(
    "Enter downward forces and distributed loads as positive. "
    "Enter applied moments as clockwise-positive."
)

tab1, tab2, tab3 = st.tabs([
    "Point loads",
    "Applied moments",
    "Distributed loads"
])

with tab1:

    point_df = st.data_editor(
        pd.DataFrame([
            {"P (kN)": 20.0, "Position x (m)": 2.0}
        ]),
        num_rows="dynamic",
        use_container_width=True,
        key="point_editor"
    )

with tab2:

    moment_df = st.data_editor(
        pd.DataFrame({
            "M (kN·m)": pd.Series(dtype="float64"),
            "Position x (m)": pd.Series(dtype="float64")
        }),
        num_rows="dynamic",
        use_container_width=True,
        key="moment_editor",
        column_config={
            "M (kN·m)": st.column_config.NumberColumn(
                "M (kN·m)",
                format="%.3f"
            ),
            "Position x (m)": st.column_config.NumberColumn(
                "Position x (m)",
                format="%.3f"
            )
        }
    )

with tab3:

    dist_df = st.data_editor(
        pd.DataFrame([
            {
                "q1 (kN/m)": 10.0,
                "q2 (kN/m)": 10.0,
                "Start x1 (m)": L/2,
                "End x2 (m)": L
            }
        ]),
        num_rows="dynamic",
        use_container_width=True,
        key="dist_editor"
    )


# =====================================================
# NUMERICAL INPUT PROCESSING
# =====================================================

def records(df, mapping):

    output = []

    for _, row in df.iterrows():

        values = {}
        valid_row = True

        for key, column in mapping.items():

            value = pd.to_numeric(
                row[column],
                errors="coerce"
            )

            if pd.isna(value):
                valid_row = False
                break

            values[key] = float(value)

        if valid_row:
            output.append(values)

    return output


point_loads = records(
    point_df,
    {
        "P": "P (kN)",
        "x": "Position x (m)"
    }
)

moments = records(
    moment_df,
    {
        "M": "M (kN·m)",
        "x": "Position x (m)"
    }
)

distributed_loads = records(
    dist_df,
    {
        "q1": "q1 (kN/m)",
        "q2": "q2 (kN/m)",
        "x1": "Start x1 (m)",
        "x2": "End x2 (m)"
    }
)


# =====================================================
# VALIDATION
# =====================================================

errors = []

for load in point_loads:

    if not 0 <= load["x"] <= L:
        errors.append(
            "Point load must be within the beam."
        )

for load in moments:

    if not 0 <= load["x"] <= L:
        errors.append(
            "Applied moment must be within the beam."
        )

for load in distributed_loads:

    if not (
        0 <= load["x1"] < load["x2"] <= L
    ):
        errors.append(
            "Distributed load must have valid start/end positions."
        )

if left_support == "Free" and right_support == "Free":
    errors.append("Both ends cannot be free.")

if left_support == "Free" and right_support != "Fixed":
    errors.append("Free left end requires fixed right end.")

if right_support == "Free" and left_support != "Fixed":
    errors.append("Free right end requires fixed left end.")

if left_support == "Roller" and right_support == "Roller":
    errors.append(
        "Two roller supports do not provide horizontal restraint."
    )

if not point_loads and not moments and not distributed_loads:
    errors.append(
        "Please enter at least one load or applied moment."
    )


# =====================================================
# ANALYSIS
# =====================================================

if st.button(
    "🚀 ANALYZE BEAM",
    type="primary",
    use_container_width=True
):

    if errors:

        for error in set(errors):
            st.error(error)

    else:

        try:

            (
                nodes, d, reactions,
                x, V, M, y
            ) = solve_beam(
                L, EI,
                left_support,
                right_support,
                point_loads,
                moments,
                distributed_loads,
                refinement
            )

            st.divider()
            st.header("📊 Analysis results")

            left_v = reactions[0]
            right_v = reactions[-2]

            left_m = (
                reactions[1]
                if left_support == "Fixed" else 0
            )

            right_m = (
                reactions[-1]
                if right_support == "Fixed" else 0
            )

                                # Results dashboard
            c1, c2, c3, c4, c5 = st.columns(5)

            c1.metric(
                "Reaction A",
                f"{left_v:.3f} kN"
            )

            c2.metric(
                "Reaction B",
                f"{right_v:.3f} kN"
            )

            c3.metric(
                "Maximum |Shear|",
                f"{np.max(np.abs(V)):.3f} kN"
            )

            c4.metric(
                "Maximum |Moment|",
                f"{np.max(np.abs(M)):.3f} kN·m"
            )

            c5.metric(
                "Maximum |Deflection|",
                f"{np.max(np.abs(y))*1000:.3f} mm"
            )

            if left_support == "Fixed" or right_support == "Fixed":

                st.write(
                    f"Reaction moments (CCW positive): "
                    f"A = {left_m:.3f} kN·m | "
                    f"B = {right_m:.3f} kN·m"
                )

            # SFD
            st.subheader("Shear Force Diagram")

            st.plotly_chart(
                make_graph(
                    x, V,
                    "Shear Force Diagram (SFD)",
                    "Shear force (kN)"
                ),
                use_container_width=True
            )

            # BMD
            st.subheader("Bending Moment Diagram")

            st.plotly_chart(
                make_graph(
                    x, M,
                    "Bending Moment Diagram (BMD)",
                    "Bending moment (kN·m)"
                ),
                use_container_width=True
            )

            # Deflection
            st.subheader("Deflection Diagram")

            st.plotly_chart(
                make_graph(
                    x, y*1000,
                    "Beam Deflection",
                    "Deflection (mm)"
                ),
                use_container_width=True
            )

            # Critical values
            idx_max_m = np.argmax(M)
            idx_min_m = np.argmin(M)

            idx_max_v = np.argmax(V)
            idx_min_v = np.argmin(V)

            idx_def = np.argmax(np.abs(y))

            summary = pd.DataFrame([
                [
                    "Maximum bending moment",
                    M[idx_max_m],
                    x[idx_max_m],
                    "kN·m"
                ],
                [
                    "Minimum bending moment",
                    M[idx_min_m],
                    x[idx_min_m],
                    "kN·m"
                ],
                [
                    "Maximum shear force",
                    V[idx_max_v],
                    x[idx_max_v],
                    "kN"
                ],
                [
                    "Minimum shear force",
                    V[idx_min_v],
                    x[idx_min_v],
                    "kN"
                ],
                [
                    "Maximum absolute deflection",
                    y[idx_def]*1000,
                    x[idx_def],
                    "mm"
                ]
            ], columns=[
                "Quantity",
                "Value",
                "Location (m)",
                "Unit"
            ])

            st.subheader("Critical values")

            st.dataframe(
                summary,
                hide_index=True,
                use_container_width=True
            )

            # Support reactions
            reaction_table = pd.DataFrame([
                ["A", left_support, left_v, left_m],
                ["B", right_support, right_v, right_m]
            ], columns=[
                "End",
                "Support",
                "Vertical reaction (kN)",
                "Reaction moment (kN·m)"
            ])

            st.subheader("Support reactions")

            st.dataframe(
                reaction_table,
                hide_index=True,
                use_container_width=True
            )

            # Numerical output
            with st.expander("View numerical results"):

                result_df = pd.DataFrame({
                    "x (m)": x,
                    "Shear (kN)": V,
                    "Moment (kN·m)": M,
                    "Deflection (mm)": y*1000
                })

                st.dataframe(
                    result_df,
                    use_container_width=True
                )

                st.download_button(
                    "Download CSV results",
                    result_df.to_csv(index=False).encode("utf-8"),
                    file_name="BeamLab_Results.csv",
                    mime="text/csv"
                )

            # =================================================
            # PDF REPORT
            # =================================================

            pdf_bytes = create_pdf_report(
                L, EI,
                left_support, right_support,
                point_loads, moments, distributed_loads,
                reaction_table, summary,
                x, V, M, y
            )

            # =================================================
            # EXCEL WORKBOOK
            # =================================================

            excel_buffer = BytesIO()

            with pd.ExcelWriter(
                excel_buffer,
                engine="openpyxl"
            ) as writer:

                result_df.to_excel(
                    writer,
                    sheet_name="Beam Results",
                    index=False
                )

                summary.to_excel(
                    writer,
                    sheet_name="Critical Values",
                    index=False
                )

                reaction_table.to_excel(
                    writer,
                    sheet_name="Reactions",
                    index=False
                )

                pd.DataFrame(
                    point_loads,
                    columns=["P", "x"]
                ).to_excel(
                    writer,
                    sheet_name="Point Loads",
                    index=False
                )

                pd.DataFrame(
                    moments,
                    columns=["M", "x"]
                ).to_excel(
                    writer,
                    sheet_name="Applied Moments",
                    index=False
                )

                pd.DataFrame(
                    distributed_loads,
                    columns=["q1", "q2", "x1", "x2"]
                ).to_excel(
                    writer,
                    sheet_name="Distributed Loads",
                    index=False
                )

                settings_df = pd.DataFrame({
                    "Parameter": [
                        "Beam length (m)",
                        "Flexural rigidity EI (kN.m2)",
                        "Left support",
                        "Right support",
                        "Mesh refinement"
                    ],
                    "Value": [
                        L,
                        EI,
                        left_support,
                        right_support,
                        refinement
                    ]
                })

                settings_df.to_excel(
                    writer,
                    sheet_name="Beam Settings",
                    index=False
                )

            excel_buffer.seek(0)

            # Download buttons
            st.subheader("📥 Download analysis reports")

            download_col1, download_col2 = st.columns(2)

            with download_col1:

                st.download_button(
                    "📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name="BeamLab_Engineering_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

            with download_col2:

                st.download_button(
                    "📊 Download Excel Workbook",
                    data=excel_buffer.getvalue(),
                    file_name="BeamLab_Results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )

            st.info(
                "Educational analysis prototype. "
                "Assumes linear-elastic Euler–Bernoulli beam theory, "
                "constant EI and small deflections. "
                "Independent verification is required before engineering design use."
            )

        except Exception as exc:

            st.error(f"Analysis error: {exc}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "BeamLab | Structural Engineering Analysis Platform | "
    "Educational prototype"
)
