"""FraudGuard: credit card fraud detection, explained."""
import streamlit as st

import theme
import ui
import views
from core import Ctx, build_stream, load_assets, reference_ranges, sweep
from ui import show

st.set_page_config(page_title="FraudGuard", layout="wide", initial_sidebar_state="collapsed")
theme.apply()
theme.ensure_theme_file()
views.init_state()

model, metrics, scored = load_assets()
stream = build_stream(scored)
v_range, amt_range = reference_ranges(scored) # type: ignore
block, review, fp_cost = views.BLOCK_AT, views.REVIEW_AT, views.FALSE_ALARM_COST
sweep_table = sweep(scored["score"].values, scored["Class"].values, scored["Amount"].values, float(fp_cost))
ctx = Ctx(model=model, booster=model.get_booster(), metrics=metrics, test=scored, stream=stream, sw=sweep_table,
          v_range=v_range, amt_range=amt_range, block=block, review=review, fp_cost=fp_cost)

views.top_bar()
if not theme.theme_active():
    show(ui.note("The theme file was updated. Stop the app (Ctrl+C in the terminal) and run it again once so every control matches.",
                 "Restart needed", "warn"))

for tab, page in zip(st.tabs(views.TABS), (views.overview, views.payment, views.guided, views.live,
                                           views.investigate, views.economics, views.model_page)):
    with tab:
        page(ctx)