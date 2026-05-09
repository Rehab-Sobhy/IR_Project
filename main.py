import re
from collections import Counter
from typing import List, Set
from pathlib import Path
from tkinter import Tk, StringVar, ttk, END
from tkinter.scrolledtext import ScrolledText

from loader import load_documents
from preprocessing import init_preprocessing, preprocess
from term_document_matrix import build_term_document_matrix, boolean_query
from inverted_index import build_inverted_index, boolean_query_inverted
from tf_idf import compute_tfidf, compute_lsa, query_tfidf, query_lsa


def preprocess_query(query: str, stemmer, stop_words: Set[str]) -> str:
    tokens = re.findall(r"\(|\)|AND|OR|NOT|[^()\s]+", query, flags=re.IGNORECASE)
    normalized: List[str] = []
    for token in tokens:
        upper = token.upper()
        if upper in {"AND", "OR", "NOT", "(", ")"}:
            normalized.append(upper)
        else:
            processed = preprocess(token, stemmer, stop_words)
            if processed:
                normalized.append(processed[0])

    output: List[str] = []
    prev_token = None
    for token in normalized:
        if prev_token and prev_token not in {"AND", "OR", "NOT", "("} and token not in {"AND", "OR", "NOT", ")"}:
            output.append("AND")
        output.append(token)
        prev_token = token

    return " ".join(output)


def preprocess_query_terms(query: str, stemmer, stop_words: Set[str]) -> List[str]:
    tokens = re.findall(r"\(|\)|AND|OR|NOT|[^()\s]+", query, flags=re.IGNORECASE)
    processed_terms: List[str] = []
    for token in tokens:
        upper = token.upper()
        if upper in {"AND", "OR", "NOT", "(", ")"}:
            continue

        term_tokens = preprocess(token, stemmer, stop_words)
        if term_tokens:
            processed_terms.extend(term_tokens)

    return processed_terms


class SearchEngine:
    def __init__(self):
        self.stemmer, self.stop_words = init_preprocessing()
        self.docs, self.labels = load_documents("data")
        processed_tokens = [preprocess(text, self.stemmer, self.stop_words) for text in self.docs]
        processed_docs = [" ".join(tokens) for tokens in processed_tokens]

        self.vectorizer, self.tdm, self.terms = build_term_document_matrix(processed_docs)
        self.inverted_index = build_inverted_index(processed_tokens)
        self.tfidf_vectorizer, self.tfidf_matrix, self.tfidf_terms = compute_tfidf(processed_docs)
        self.lsa_model, self.lsa_matrix = compute_lsa(self.tfidf_matrix, n_components=50)

    def search(self, query: str, mode: str, category: str = "All") -> List[int]:
        if mode in {"Boolean matrix", "Boolean inverted index", "Term-Document Matrix", "Inverted Index"}:
            normalized_query = preprocess_query(query, self.stemmer, self.stop_words)
            if not normalized_query:
                return []

            if mode in {"Boolean inverted index", "Inverted Index"}:
                indices = boolean_query_inverted(normalized_query, self.inverted_index, len(self.docs))
            else:
                indices = boolean_query(normalized_query, self.vectorizer, self.tdm)
        else:
            terms = preprocess_query_terms(query, self.stemmer, self.stop_words)
            if not terms:
                return []
            query_text = " ".join(terms)

            if mode in {"TF-IDF ranking", "TF-IDF", "TF-IDF + Cosine Similarity"}:
                ranked = query_tfidf(query_text, self.tfidf_vectorizer, self.tfidf_matrix, top_n=50)
            else:
                ranked = query_lsa(query_text, self.tfidf_vectorizer, self.lsa_model, self.lsa_matrix, top_n=50)

            indices = [doc_idx for doc_idx, _score in ranked]

        if category != "All":
            indices = [idx for idx in indices if self.labels[idx] == category]
        
        return indices


class SearchGUI:
    def __init__(self, root, engine: SearchEngine):
        self.root = root
        self.engine = engine
        self.docs = engine.docs
        self.labels = engine.labels
        self.stemmer = engine.stemmer
        self.stop_words = engine.stop_words
        
        self.search_mode_var = StringVar(value="TF-IDF + Cosine Similarity")

        root.title("Search Project")
        root.geometry("920x680")
        root.resizable(False, False)
        root.configure(background="#f4f7fb")

        self.category_var = StringVar(value="All")
        self.query_var = StringVar()
        self.status_var = StringVar(value="Enter a query and press Search.")

        self.categories = ["All"] + sorted(set(self.labels))
        self._configure_style()
        self._build_widgets()

    def _configure_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("Header.TLabel", background="#eef3fb", foreground="#1f3a6e", font=("Segoe UI", 20, "bold"))
        style.configure("Subheader.TLabel", background="#eef3fb", foreground="#4b5f7b", font=("Segoe UI", 10))
        style.configure("Info.TLabel", background="#eef3fb", foreground="#4f5c75", font=("Segoe UI", 10))
        style.configure("Status.TLabel", background="#eef3fb", foreground="#4a5b73", font=("Segoe UI", 9))
        style.configure("Accent.TButton", background="#3d72b4", foreground="#ffffff", font=("Segoe UI", 10, "bold"), relief="flat")
        style.map("Accent.TButton", background=[("active", "#5a89c7"), ("pressed", "#2f5a99")])
        style.configure("Card.TFrame", background="#ffffff", relief="flat", borderwidth=0)
        style.configure("Search.TEntry", fieldbackground="#f8fbff", background="#f8fbff", foreground="#1f3a6e")
        style.map("Search.TEntry", fieldbackground=[("active", "#ffffff")])
        style.configure("Result.Treeview", background="#ffffff", fieldbackground="#ffffff", foreground="#1f3a6e", rowheight=30)
        style.configure("Result.Treeview.Heading", background="#3d72b4", foreground="#ffffff", font=("Segoe UI", 10, "bold"))
        style.map("Result.Treeview", background=[("selected", "#d5e4fb")])

    def _build_widgets(self):
        outer_padding = {"padx": 16, "pady": 12}
        form_padding = {"padx": 12, "pady": 10}

        header_frame = ttk.Frame(self.root, style="Card.TFrame")
        header_frame.grid(row=0, column=0, columnspan=4, sticky="ew", **outer_padding)
        header_frame.configure(style="Card.TFrame")

        header = ttk.Label(header_frame, text="Document Search", style="Header.TLabel")
        header.grid(row=0, column=0, sticky="w")

        tagline = ttk.Label(header_frame, text="Search across your dataset with boolean, TF-IDF, or LSA modes and category filters.", style="Subheader.TLabel")
        tagline.grid(row=1, column=0, sticky="w", pady=(4, 0))

        info = ttk.Label(
            self.root,
            text=f"Loaded {len(self.docs)} documents from {len(set(self.labels))} categories.",
            style="Info.TLabel",
        )
        info.grid(row=1, column=0, columnspan=4, sticky="w", padx=16)

        search_card = ttk.Frame(self.root, style="Card.TFrame")
        search_card.grid(row=2, column=0, columnspan=4, sticky="ew", padx=16, pady=(10, 0))
        search_card.columnconfigure(1, weight=1)
        search_card.columnconfigure(2, weight=0)

        mode_label = ttk.Label(search_card, text="Search mode:", style="Subheader.TLabel")
        mode_label.grid(row=0, column=0, sticky="w", **form_padding)
        mode_combo = ttk.Combobox(
            search_card,
            textvariable=self.search_mode_var,
            values=["Term-Document Matrix", "Inverted Index", "TF-IDF + Cosine Similarity"],
            state="readonly",
            width=30,
        )
        mode_combo.grid(row=0, column=1, sticky="ew", **form_padding)

        category_label = ttk.Label(search_card, text="Category filter:", style="Subheader.TLabel")
        category_label.grid(row=1, column=0, sticky="w", **form_padding)
        category_combo = ttk.Combobox(search_card, textvariable=self.category_var, values=self.categories, state="readonly", width=30)
        category_combo.grid(row=1, column=1, sticky="ew", **form_padding)

        query_label = ttk.Label(search_card, text="Search query:", style="Subheader.TLabel")
        query_label.grid(row=2, column=0, sticky="w", **form_padding)
        query_entry = ttk.Entry(search_card, textvariable=self.query_var, width=68, style="Search.TEntry")
        query_entry.grid(row=2, column=1, sticky="ew", **form_padding)
        query_entry.insert(0, "computer AND graphics")
        query_entry.focus()

        search_button = ttk.Button(search_card, text="Search", style="Accent.TButton", command=self.on_search)
        search_button.grid(row=0, column=2, rowspan=3, sticky="nsew", padx=(0, 12), pady=14)

        example_label = ttk.Label(self.root, text="Try: computer AND graphics | sports OR health | space AND NOT politics. Switch mode to perform inverted-index or ranked TF-IDF/LSA retrieval.", style="Subheader.TLabel")
        example_label.grid(row=3, column=0, columnspan=4, sticky="w", padx=16, pady=(8, 0))

        result_card = ttk.Frame(self.root, style="Card.TFrame")
        result_card.grid(row=4, column=0, columnspan=4, sticky="nsew", padx=16, pady=(10, 0))
        result_card.columnconfigure(0, weight=1)
        result_card.rowconfigure(0, weight=1)

        self.results_list = ttk.Treeview(result_card, columns=("category", "excerpt"), show="headings", height=14, style="Result.Treeview")
        self.results_list.heading("category", text="Category")
        self.results_list.heading("excerpt", text="Document excerpt")
        self.results_list.column("category", width=190, anchor="center")
        self.results_list.column("excerpt", width=700, anchor="w")
        self.results_list.grid(row=0, column=0, sticky="nsew", padx=(12, 0), pady=12)
        self.results_list.bind("<<TreeviewSelect>>", self.on_result_select)

        self.results_list.tag_configure("oddrow", background="#fafbff")
        self.results_list.tag_configure("evenrow", background="#eef3fb")

        scrollbar = ttk.Scrollbar(result_card, orient="vertical", command=self.results_list.yview)
        self.results_list.configure(yscroll=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky="ns", padx=(0, 12), pady=12)

        self.detail_text = ScrolledText(self.root, width=108, height=8, wrap="word", font=("Segoe UI", 10), background="#ffffff", relief="flat", borderwidth=1)
        self.detail_text.grid(row=5, column=0, columnspan=4, sticky="ew", padx=16, pady=(12, 0))
        self.detail_text.configure(state="disabled")

        status_label = ttk.Label(self.root, textvariable=self.status_var, style="Status.TLabel")
        status_label.grid(row=6, column=0, columnspan=4, sticky="w", padx=16, pady=(10, 14))

        self.root.bind("<Return>", lambda event: self.on_search())

    def on_search(self):
        raw_query = self.query_var.get().strip()
        if not raw_query:
            self.status_var.set("Please enter a search query.")
            return

        try:
            mode = self.search_mode_var.get()
            category = self.category_var.get()
            
            indices = self.engine.search(raw_query, mode, category)
            
            if not indices and raw_query:
                # Check if it was because of preprocessing
                terms = preprocess_query_terms(raw_query, self.stemmer, self.stop_words)
                if not terms:
                    self.status_var.set("Query terms were removed after preprocessing. Try different words.")
                    return

            self._display_results(indices)
            self.status_var.set(f"Found {len(indices)} matching documents.")
        except ValueError as error:
            self.status_var.set(f"Invalid query: {error}")

    def _display_results(self, indices: List[int]) -> None:
        for row in self.results_list.get_children():
            self.results_list.delete(row)

        for index, doc_index in enumerate(indices):
            excerpt = self.docs[doc_index].replace("\n", " ")[:180].strip()
            tag = "evenrow" if index % 2 == 0 else "oddrow"
            self.results_list.insert("", END, iid=str(doc_index), values=(self.labels[doc_index], excerpt), tags=(tag,))

        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", END)
        if indices:
            self.detail_text.insert(END, "Select a result to see the full excerpt here.")
        else:
            self.detail_text.insert(END, "No documents match your query.")
        self.detail_text.configure(state="disabled")

    def on_result_select(self, event):
        selected = self.results_list.selection()
        if not selected:
            return

        doc_index = int(selected[0])
        excerpt = self.docs[doc_index].strip()
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", END)
        self.detail_text.insert(END, f"Category: {self.labels[doc_index]}\n\n{excerpt}")
        self.detail_text.configure(state="disabled")


def main() -> None:
    engine = SearchEngine()
    
    print("Loaded", len(engine.docs), "documents from", len(set(engine.labels)), "categories.")
    print("Top categories:", Counter(engine.labels).most_common(10))
    print("Term-document matrix shape:", engine.tdm.shape)
    print("Inverted index terms:", len(engine.inverted_index))
    print("TF-IDF matrix shape:", engine.tfidf_matrix.shape)
    print("LSA matrix shape:", engine.lsa_matrix.shape)
    print("Example terms from the corpus:", engine.terms[:20])

    root = Tk()
    SearchGUI(root, engine)
    root.mainloop()


if __name__ == "__main__":
    main()
