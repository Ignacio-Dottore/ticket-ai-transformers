import streamlit as st
import polars as pl

# Load your dataset
tickets = pl.read_csv("/home/dotto/projects/TicketAI/data/dummy.csv")

# Title and table
st.title("Tickets Data Explorer")
st.dataframe(tickets.head(1000).to_pandas(),width="stretch")
