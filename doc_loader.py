from langchain_community.document_loaders import Docx2txtLoader

loader = Docx2txtLoader('FedEx Medtronic BRD.docx')
documents = loader.load()