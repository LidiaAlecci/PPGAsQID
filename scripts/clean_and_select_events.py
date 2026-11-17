"""
This script processes event and attendance data for a specific sensor,
filters relevant events, and creates a structured folder for E4 data per participant.
Participant 'PR' and 'PL' are excluded (as they represent respectively data from the right hand
and the left hand of the professor).
The script adjusts timestamps to account for timezone offsets and saves the processed data in parquet format.
"""

import os
import shutil
import pandas as pd
import pytz
import logging
from datetime import datetime as dt, timedelta
from typing import List
from utilities import add_timestamp_to_e4, get_timezone_offset

# Snakemake parameters and inputs
smk = snakemake  # Snakemake object
# Path to first course events data
course_01_events_path: str = smk.input.course_01_events
# Path to second course events data
course_02_events_path: str = smk.input.course_02_events
attendance_path: str = smk.input.attendance  # Path to attendance data
# Events to select from the data
select_events: List[str] = smk.params.select_events
timezone: str = smk.params.timezone  # Timezone for adjusting timestamps
sensor: str = smk.params.sensor  # Sensor type (e.g., 'BVP')
e4_path: str = smk.input.e4  # Path to the E4 raw data
log_path: str = smk.log.log  # Path for the log file
output_folder_path: str = smk.output.folder  # Path to save the processed data

# Setup logging configuration
logging.basicConfig(filename=log_path,
                    filemode='a',
                    format='%(asctime)s,%(msecs)d - %(name)s - %(levelname)s - %(message)s',
                    datefmt='%H:%M:%S',
                    level=logging.INFO)
log = logging.getLogger(os.path.splitext(os.path.basename(__file__))[0])

# Load data from input files
course01_events: pd.DataFrame = pd.read_csv(course_01_events_path)
course02_events: pd.DataFrame = pd.read_csv(course_02_events_path)
attendance: pd.DataFrame = pd.read_csv(attendance_path)

# Concatenate events and filter selected event types
courses_events: pd.DataFrame = pd.concat([course01_events, course02_events])
courses_events_to_select = courses_events[courses_events['Event Type'].isin(
    select_events)]

# Filter attendance data by relevant dates
dates = courses_events_to_select['Date'].unique()
attendance = attendance[attendance['date'].isin(dates)]

# Prepare the output directory
new_folder: str = output_folder_path
if os.path.exists(new_folder):
    shutil.rmtree(new_folder)
os.makedirs(new_folder)

# Define list of participants, excluding 'PR' and 'PL'
participants = list(attendance['participant_id'].unique())
participants.remove('PR')
participants.remove('PL')

# Process data for each participant and event date
for participant_id in participants:
    subset_attendance = attendance[attendance['participant_id']
                                   == participant_id]
    participant_folder: str = os.path.join(new_folder, participant_id)

    for date in subset_attendance['date'].unique():
        # Adjust the date to include a day and time component (the specific hour is not important)
        # This ensures accurate timezone determination by accounting for factors such as daylight saving time.
        date_as_datetime = dt.strptime(date, '%Y-%m-%d') + timedelta(hours=8)

        # Verify only one entry exists per participant per date
        assert len(subset_attendance[subset_attendance['date'] == date]) == 1

        # Extract device ID and lecture details
        device_id: str = subset_attendance[subset_attendance['date']
                                           == date]['device_id'].iloc[0]
        lecture: str = subset_attendance[subset_attendance['date']
                                         == date]['lecture'].iloc[0]

        # Retrieve start and end times for each event
        starts = courses_events_to_select[(courses_events_to_select['Lecture'] == lecture) &
                                          (courses_events_to_select['Date'] == date)]['Date Event Start'].values
        ends = courses_events_to_select[(courses_events_to_select['Lecture'] == lecture) &
                                        (courses_events_to_select['Date'] == date)]['Date Event Finish'].values

        # Create participant's date-specific folder
        os.makedirs(os.path.join(participant_folder, date))

        # Load the E4 sensor data for the specific date and device
        df: pd.DataFrame = pd.read_csv(os.path.join(
            e4_path, date, device_id, f'{sensor}.csv'), header=None)

        # Adjust timestamps by timezone offset
        df = add_timestamp_to_e4(df, sensor, timezone_offset=get_timezone_offset(
            date_as_datetime, pytz.timezone(timezone)))

        # Filter data for each event start-end period and compile results
        new_dfs = []
        for start, end in zip(starts, ends):
            start_time = (dt.strptime(start, '%Y-%m-%d %H:%M:%S') -
                          dt(1970, 1, 1)).total_seconds()
            end_time = (dt.strptime(end, '%Y-%m-%d %H:%M:%S') -
                        dt(1970, 1, 1)).total_seconds()
            new_dfs.append(df[df['time_s'].between(start_time, end_time)])

        # Concatenate filtered data and save to parquet format
        new_df: pd.DataFrame = pd.concat(new_dfs, ignore_index=True)
        if len(new_df) == 0:
            log.warning('No data for participant %s on %s for sensor %s.',
                        participant_id, date, sensor)
        else:
            new_df.to_parquet(os.path.join(participant_folder, date,
                                           f'{sensor}.parquet'), index=False)
