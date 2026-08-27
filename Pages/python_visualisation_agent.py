import streamlit as st
import pandas as pd
import os
import json
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from Pages.backend import PythonChatbot, InputData
from Pages.graph.nodes import GEMINI_MODEL
import pickle


def format_message_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("text"):
                parts.append(block["text"])
            elif hasattr(block, "text"):
                parts.append(block.text)
        return "\n\n".join(part.strip() for part in parts if part and str(part).strip())
    return str(content).strip()


def should_display_message(msg) -> bool:
    if isinstance(msg, ToolMessage):
        return False
    text = format_message_content(getattr(msg, "content", ""))
    if isinstance(msg, HumanMessage):
        return bool(text) and not text.startswith("The following data is available")
    if isinstance(msg, AIMessage):
        return bool(text)
    return False

load_dotenv()

# Create uploads directory if it doesn't exist
if not os.path.exists("uploads"):
    os.makedirs("uploads")

st.title("Data Analysis Dashboard")

st.sidebar.header("Settings")
if os.environ.get("GOOGLE_API_KEY"):
    st.sidebar.caption("Gemini API key loaded from `.env`.")
else:
    st.sidebar.caption("No API key found. Paste one below or add GOOGLE_API_KEY to `.env`.")
st.sidebar.caption(f"Model: `{GEMINI_MODEL}`")
api_key = st.sidebar.text_input(
    "Google Gemini API key (optional override)",
    type="password",
    value=st.session_state.get("google_api_key", ""),
    help="Leave blank to use GOOGLE_API_KEY from .env",
    placeholder="Override key (optional)",
)
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key.strip()
    st.session_state["google_api_key"] = api_key.strip()

EXAMPLE_QUESTIONS = """
After you **upload and select CSVs** in Data Management, try questions like:

- What columns are in the data, and how many rows are there?
- Summarize missing values and data types.
- Show the first 10 rows and describe each column.
- Plot a histogram of the main numeric column.
- What are the most common values in each categorical column?

If you uploaded the Kaggle fraud / transactions files:

- How many transactions are there, and what is the total amount?
- Plot transaction amounts over time.
- Which merchant categories have the highest spend?
- Join transactions with users and summarize spend by customer segment.
- Compare card types and credit limits in `cards_data`.
"""

# Load data dictionary
with open('data_dictionary.json', 'r') as f:
    data_dictionary = json.load(f)

tab1, tab2, tab3 = st.tabs(["Data Management", "Chat Interface", "Debug"])

with tab1:
    # File upload section
    uploaded_files = st.file_uploader("Upload CSV files", type="csv", accept_multiple_files=True)

    if uploaded_files:
        # Save uploaded files
        for file in uploaded_files:
            with open(os.path.join("uploads", file.name), "wb") as f:
                f.write(file.getbuffer())
        st.success("Files uploaded successfully!")

    # Get list of available CSV files
    available_files = [f for f in os.listdir("uploads") if f.endswith('.csv')]

    if available_files:
        # File selection
        selected_files = st.multiselect(
            "Select files to analyze",
            available_files,
            key="selected_files"
        )
        
        # Dictionary to store new descriptions
        new_descriptions = {}
        
        if selected_files:
            # Create tabs for each selected file
            file_tabs = st.tabs(selected_files)
            
            # Display dataframe previews and data dictionary info in tabs
            for tab, filename in zip(file_tabs, selected_files):
                with tab:
                    try:
                        df = pd.read_csv(os.path.join("uploads", filename))
                        st.write(f"Preview of {filename}:")
                        st.dataframe(df.head())
                        
                        # Display/edit data dictionary information
                        st.subheader("Dataset Information")
                        
                        if filename in data_dictionary:
                            info = data_dictionary[filename]
                            current_description = info.get('description', '')
                        else:
                            current_description = ''
                            
                        new_descriptions[filename] = st.text_area(
                            "Dataset Description",
                            value=current_description,
                            key=f"description_{filename}",
                            help="Provide a description of this dataset"
                        )
                        
                        if filename in data_dictionary:
                            info = data_dictionary[filename]
                            
                            if 'coverage' in info:
                                st.write(f"**Coverage:** {info['coverage']}")
                                
                            if 'features' in info:
                                st.write("**Features:**")
                                for feature in info['features']:
                                    st.write(f"- {feature}")
                                    
                            if 'usage' in info:
                                st.write("**Usage:**")
                                if isinstance(info['usage'], list):
                                    for use in info['usage']:
                                        st.write(f"- {use}")
                                else:
                                    st.write(f"- {info['usage']}")
                                    
                            if 'linkage' in info:
                                st.write(f"**Linkage:** {info['linkage']}")
                                
                    except Exception as e:
                        st.error(f"Error loading {filename}: {str(e)}")
            
            # Save button for descriptions
            if st.button("Save Descriptions"):
                for filename, description in new_descriptions.items():
                    if description:  # Only update if description is not empty
                        if filename not in data_dictionary:
                            data_dictionary[filename] = {}
                        data_dictionary[filename]['description'] = description
                
                # Save updated data dictionary
                with open('data_dictionary.json', 'w') as f:
                    json.dump(data_dictionary, f, indent=4)
                st.success("Descriptions saved successfully!")
                
    else:
        st.info("No CSV files available. Please upload some files first.")

with tab2:
    def on_submit_user_query():
        st.session_state.pop("chat_error", None)
        if not os.environ.get("GOOGLE_API_KEY"):
            st.session_state["chat_error"] = (
                "Add a valid Google Gemini API key in the sidebar, then try again."
            )
            return
        user_query = st.session_state['user_input']
        input_data_list = [
            InputData(
                variable_name=f"{file.split('.')[0]}", 
                data_path=os.path.abspath(os.path.join("uploads", file)), 
                data_description=data_dictionary.get(file, {}).get('description', '')
            ) 
            for file in selected_files
        ]
        try:
            st.session_state.visualisation_chatbot.user_sent_message(user_query, input_data=input_data_list)
        except Exception as e:
            err = str(e)
            if "API_KEY_INVALID" in err or "API key not valid" in err:
                st.session_state["chat_error"] = (
                    "The Gemini API key is not valid. Create a new key at "
                    "https://aistudio.google.com/apikey, paste it in the sidebar, "
                    "then send the question again."
                )
            elif "RESOURCE_EXHAUSTED" in err or "429" in err:
                st.session_state["chat_error"] = (
                    "Gemini free-tier quota was exceeded (this model allows only a few "
                    "requests per minute). Wait about a minute, then send one question. "
                    "Enable billing in Google AI Studio if you need higher limits."
                )
            else:
                st.session_state["chat_error"] = err.split("Traceback:")[0].strip()

    if st.session_state.get("chat_error"):
        st.error(st.session_state["chat_error"])

    with st.expander("Example questions you can ask", expanded=False):
        st.markdown(EXAMPLE_QUESTIONS)

    if 'selected_files' in st.session_state and st.session_state['selected_files']:
        if 'visualisation_chatbot' not in st.session_state:
            st.session_state.visualisation_chatbot = PythonChatbot()
        chat_container = st.container(height=500)
        with chat_container:
            # Display chat history with associated images
            for msg_index, msg in enumerate(st.session_state.visualisation_chatbot.chat_history):
                if not should_display_message(msg):
                    continue
                text = format_message_content(msg.content)
                msg_col, img_col = st.columns([2, 1])
                
                with msg_col:
                    if isinstance(msg, HumanMessage):
                        st.chat_message("user").markdown(text)
                    elif isinstance(msg, AIMessage):
                        with st.chat_message("assistant"):
                            st.markdown(text)

                    if isinstance(msg, AIMessage) and msg_index in st.session_state.visualisation_chatbot.output_image_paths:
                        image_paths = st.session_state.visualisation_chatbot.output_image_paths[msg_index]
                        for image_path in image_paths:
                            with open(os.path.join("images/plotly_figures/pickle", image_path), "rb") as f:
                                fig = pickle.load(f)
                            st.plotly_chart(fig, use_container_width=True)
        # Chat input
        st.chat_input(placeholder="Ask me anything about your data", on_submit=on_submit_user_query, key='user_input')
    else:
        st.info("Please select files to analyze in the Data Management tab first.")

with tab3:
    if 'visualisation_chatbot' in st.session_state:
        st.subheader("Intermediate Outputs")
        for i, output in enumerate(st.session_state.visualisation_chatbot.intermediate_outputs):
            with st.expander(f"Step {i+1}"):
                if 'thought' in output:
                    st.markdown("### Thought Process")
                    st.markdown(output['thought'])
                if 'code' in output:
                    st.markdown("### Code")
                    st.code(output['code'], language="python")
                if 'output' in output:
                    st.markdown("### Output")
                    st.text(output['output'])
                else:
                    st.markdown("### Output")
                    st.text(output)
        st.info("No debug information available yet. Start a conversation to see intermediate outputs.")