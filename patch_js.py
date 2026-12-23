import re

with open("app.py", "r", encoding="utf-8") as f:
    content = f.read()

# 1. Update the chat inputs to be inside the container and use input_counter.
old_block = r"""                question = st.text_area(
                    "",
                    placeholder="发消息...",
                    label_visibility="collapsed",
                    height=60,
                    key="center_question_input",
                )
                
                tool_col1, tool_spacer1, tool_col2, tool_spacer2, tool_col3 = st.columns([1.6, 0.4, 1.6, 5.5, 1.2])
                with tool_col1:
                    if st.button("🔗 参考答案", key="toggle_ref_btn", help="填写参考答案（可选）"):
                        st.session_state.show_ref_input = not st.session_state.show_ref_input
                with tool_col2:
                    if st.button("📷 上传图片", key="toggle_image_btn", help="上传图片（可选）"):
                        st.session_state.show_image_input = not st.session_state.show_image_input
                with tool_col3:
                    send_clicked = st.button("🔺 发送", key="run_single_ask_btn", use_container_width=True, help="运行单次问答")

            single_gt = ""
            if st.session_state.show_ref_input:
                single_gt = st.text_input(
                    "参考答案（可选，用于辅助反思）",
                    placeholder="给出此题的标准答案，可空",
                    key="center_gt_input",
                )

            uploaded_image = None
            if st.session_state.show_image_input:
                uploaded_image = st.file_uploader(
                    "可选：上传图片（jpg/png/webp）",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="single_image_uploader",
                )

            if send_clicked:"""

new_block = r"""                single_gt = ""
                if st.session_state.show_ref_input:
                    single_gt = st.text_input(
                        "参考答案（可选，用于辅助反思）",
                        placeholder="给出此题的标准答案，可空",
                        key=f"center_gt_input_{st.session_state.input_counter}",
                    )

                uploaded_image = None
                if st.session_state.show_image_input:
                    uploaded_image = st.file_uploader(
                        "可选：上传图片（jpg/png/webp）",
                        type=["jpg", "jpeg", "png", "webp"],
                        key=f"single_image_uploader_{st.session_state.input_counter}",
                    )
                
                question = st.text_area(
                    "",
                    placeholder="发消息...",
                    label_visibility="collapsed",
                    height=60,
                    key=f"center_question_input_{st.session_state.input_counter}",
                )
                
                def toggle_ref():
                    st.session_state.show_ref_input = not st.session_state.show_ref_input
                    
                def toggle_image():
                    st.session_state.show_image_input = not st.session_state.show_image_input

                tool_col1, tool_spacer1, tool_col2, tool_spacer2, tool_col3 = st.columns([1.6, 0.4, 1.6, 5.5, 1.2])
                with tool_col1:
                    st.button("🔗 参考答案", key="toggle_ref_btn", help="填写参考答案（可选）", on_click=toggle_ref)
                with tool_col2:
                    st.button("📷 上传图片", key="toggle_image_btn", help="上传图片（可选）", on_click=toggle_image)
                with tool_col3:
                    send_clicked = st.button("🔺 发送", key="run_single_ask_btn", use_container_width=True, help="运行单次问答")

            if send_clicked:"""

if old_block in content:
    content = content.replace(old_block, new_block)
    print("Replaced chunk 1")
else:
    print("Chunk 1 not found!")

# 2. Add input counter increment logic
old_run_block = r"""                        st.session_state.single_result = loop.run(**run_kwargs)
                        st.rerun()"""

new_run_block = r"""                        st.session_state.single_result = loop.run(**run_kwargs)
                        st.session_state.input_counter += 1
                        st.rerun()"""

if old_run_block in content:
    content = content.replace(old_run_block, new_run_block)
    print("Replaced chunk 2")
else:
    print("Chunk 2 not found!")

with open("app.py", "w", encoding="utf-8") as f:
    f.write(content)
