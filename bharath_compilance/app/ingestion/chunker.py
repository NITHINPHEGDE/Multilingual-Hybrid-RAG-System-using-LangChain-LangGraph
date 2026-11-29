from langchain_text_splitters import RecursiveCharacterTextSplitter


splitter = RecursiveCharacterTextSplitter(
    chunk_size=2500,
    chunk_overlap=300,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ],
    add_start_index=True,
)


def chunk_documents(documents):
    """
    Split validated page documents into chunks.

    Preserves original document metadata.
    """

    if not documents:
        return []

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):

        chunk.metadata.update({
            "chunk_index": index,
            "document_id": chunk.metadata.get("document_id"),
            "page_number": chunk.metadata.get("page_number"),
            "authority": chunk.metadata.get("authority"),
            "section": chunk.metadata.get("section"),
            "language": chunk.metadata.get("language"),
            "issued_date": chunk.metadata.get("issued_date"),
            "effective_date": chunk.metadata.get("effective_date"),
        })

    return chunks