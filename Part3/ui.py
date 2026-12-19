import gradio as gr


class UI:
  def __init__(self):
    self.theme = gr.themes.Soft(
      primary_hue="indigo",
      secondary_hue="slate",
      neutral_hue="zinc",
    )
    self.demo = self.build_ui()

  def get_question(self, message: str) -> str:
    return (message or "").strip()

  def display_answer(self, question: str, answer: str, history: list | None):
    history = list(history or [])
    if not question:
      return "", history

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})
    return "", history

  def build_ui(self):
    with gr.Blocks(title="RAG") as demo:
      gr.Markdown("My cystic_fibrosis RAG")

      with gr.Tabs():
        with gr.TabItem("Chat"):
          chatbot = gr.Chatbot(height=480)

          with gr.Group():
            with gr.Row():
              msg_box = gr.Textbox(
                placeholder="Your question",
                show_label=False,
                lines=2,
                max_lines=5,
                scale=6,
                container=False,
              )
              send_btn = gr.Button("Send", variant="primary", scale=1)

      send_btn.click(
        fn=self._on_submit,
        inputs=[msg_box, chatbot],
        outputs=[msg_box, chatbot],
      )
      msg_box.submit(
        fn=self._on_submit,
        inputs=[msg_box, chatbot],
        outputs=[msg_box, chatbot],
      )
    return demo

  def _on_submit(self, message: str, history: list | None):
    question = self.get_question(message)
    if not question:
      return "", history or []

    answer = self.solve_question(question)
    return self.display_answer(question, answer, history)

  def launch(self, inbrowser: bool = True, share: bool = False):
    self.demo.launch(theme=self.theme, inbrowser=inbrowser, share=share)