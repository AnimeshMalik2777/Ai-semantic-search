import streamlit as st
import requests

st.title("🔎 Articles Semantic Search")

query = st.text_input("Enter your search query")

if st.button("Search"):

    if query:
        url = "http://127.0.0.1:8000/search"
        response = requests.get(url, params={"query": query})

        # ✅ Fix 1: get JSON data properly
        if response.status_code == 200:
            data = response.json()
        else:
            st.error("Error connecting to backend")
            st.stop()

        # ✅ Fix 2: safely get results
        results = data.get("results", [])

        if results:
            for r in results:
                st.subheader(r.get("title", "No Title"))
                st.write(r.get("text", "No Content"))

                st.write("Similarity:", r.get("similarity", "Not available"))

                # ✅ SHOW LINK (this was missing)
                if r.get("url"):
                    st.link_button("Read Full Article", r["url"])
                st.markdown("---")
        else:
            st.write("No results found")