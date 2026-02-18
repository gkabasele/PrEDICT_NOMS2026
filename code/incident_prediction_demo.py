import streamlit as st
from datetime import datetime, timedelta
import math
from pathlib import Path
from datetime import datetime
import pickle


import run_model_test as predictmodel

# CONFIG
# STREAMLIT
PAGE_SIZE = 10
MAX_NAMES = 120


# MODEL Parameter
NSTEP = 6
WIN_SIZE = 5
DATASET_PATH= Path("/home/hadoopuser/PrEDICT/notebooks/TEMPDATA/core_network_2024_with_topo_w5")
MODEL_PATH = Path("/home/hadoopuser/PrEDICT/notebooks/lucia/modelv7_best_jupyter.pth")
MAP_WID_IDX_PATH = Path("/home/hadoopuser/PrEDICT/notebooks/lucia/wid_to_idx.pkl")
GLOBAL_START_DATE =  "2023-12-31 23:50:00"
GLOBAL_END_DATE = "2024-11-11 00:25:00"

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

def is_state_complete():
    return ("windows_list" in st.session_state and
            "all_rows" in st.session_state and
            "num_impacted_dev" in st.session_state and
            "num_dev" in st.session_state)

st.set_page_config(page_title="PrEDICT - Incidents prediction", layout="wide")

# ----- Sidebar Form -----
with st.sidebar.form("date_int_form"):
    st.header("Incidents Prediction")
    
    default_date = datetime.strptime(GLOBAL_START_DATE, DATE_FORMAT).date()
    min_date = default_date
    max_date = datetime.strptime(GLOBAL_END_DATE, DATE_FORMAT).date()
    
    default_time = datetime.strptime(GLOBAL_START_DATE, DATE_FORMAT).time()
    
    start_date = st.date_input("Choose Date", value=default_date, min_value=min_date,max_value=max_date)
    start_time = st.time_input("Choose Alarm time", value=default_time)
    #start_datetime = st.text_input("First alarms datetime",value="2023-12-31 23:55:00", placeholder="2023-12-31 23:50:00")
    n_windows = st.number_input("Number of windows", min_value=1, max_value=30, value=1)
    submitted = st.form_submit_button("Predict Incidents")
    
    start_datetime = datetime.combine(start_date, start_time)

    if submitted:
        try:
            with st.spinner("Prediction in progess..."):
                with open(MAP_WID_IDX_PATH, "rb") as fp:
                    map_wid_to_idx = pickle.load(fp)
                    # Generate list of dates and dummy name data
                    windows_list, indices = predictmodel.get_indices_from_dates(map_wid_to_idx, start_datetime,n_windows, NSTEP, WIN_SIZE, GLOBAL_START_DATE)
        
        
                windows_info, win_num_dev = predictmodel.run_model_on_samples(DATASET_PATH, MODEL_PATH, indices)
            st.success("Prediction Finished")
        
            all_rows = [
                [n for n in set(windows_info[wid])]
                for wid in windows_info
            ]
            
            num_impacted_dev = [len(row) for row in all_rows]
            num_dev = win_num_dev.values()
        
            st.markdown("Windows list:")
            for wid in windows_list:
                st.write(wid)
        
            st.session_state["windows_list"] = windows_list
            st.session_state["all_rows"] = all_rows
            st.session_state["num_impacted_dev"] = num_impacted_dev
            st.session_state["num_dev"] = num_dev
            
            # Reset pagination state
            for idx in (windows_list):
                st.session_state[f"page_row_{idx}"] = 1
        except ValueError as err:
            st.error(err,icon="🚨")

# ----- Main Content -----
if is_state_complete():
    windows_list = st.session_state["windows_list"]
    all_rows = st.session_state["all_rows"]
    num_dev = st.session_state["num_dev"]
    num_impacted_dev = st.session_state["num_impacted_dev"]

    st.title("Devices with incident per windows")

    for row_idx, (wid, names, dev, impacted_dev) in enumerate(zip(windows_list, all_rows, num_dev, num_impacted_dev)):
        header_txt = f"Windows ID ({WIN_SIZE*NSTEP} min): {wid} | "
        header_txt += f"{impacted_dev}/{dev}"
        header_txt += f"({(impacted_dev/dev)*100:.2f}%)"
        st.subheader(header_txt)

        page_key = f"page_row_{row_idx}"
        total_pages = math.ceil(len(names) / PAGE_SIZE)

        # Initialize page if not already in state
        if page_key not in st.session_state:
            st.session_state[page_key] = 1
            
        current_page = st.session_state[page_key]
        
        
        # Navigation buttons
        cols = st.columns([1, 2, 1])
        with cols[0]:
            if st.button("< Prev", key=f"prev_{row_idx}"):
                if current_page > 1:
                    st.session_state[page_key] -= 1
        with cols[2]:
            if st.button("Next >", key=f"next_{row_idx}"):
                if current_page < total_pages:
                    st.session_state[page_key] += 1
        

        # Show current page of names
        start = (st.session_state[page_key] - 1) * PAGE_SIZE
        end = start + PAGE_SIZE
        for name in names[start:end]:
            st.write(f"- {name}")
        
        #st.write(", ".join(names[start:end]))
        st.caption(f"Page {st.session_state[page_key]} of {total_pages}")
else:
    st.info("Fill the form in the sidebar and click 'Make Prediction' to begin.")

