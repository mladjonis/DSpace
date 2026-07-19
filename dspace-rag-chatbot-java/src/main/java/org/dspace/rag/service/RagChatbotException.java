package org.dspace.rag.service;

import org.dspace.rag.model.RagErrorResponse;

public class RagChatbotException extends Exception {

    private final int statusCode;
    private final RagErrorResponse errorBody;

    public RagChatbotException(int statusCode, RagErrorResponse errorBody) {
        super(errorBody != null && errorBody.getError() != null
            ? errorBody.getError()
            : "RAG chatbot error: " + statusCode);
        this.statusCode = statusCode;
        this.errorBody = errorBody;
    }

    public int getStatusCode() {
        return statusCode;
    }

    public RagErrorResponse getErrorBody() {
        return errorBody;
    }
}
