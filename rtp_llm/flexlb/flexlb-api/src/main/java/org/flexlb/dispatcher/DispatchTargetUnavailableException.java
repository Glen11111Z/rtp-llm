package org.flexlb.dispatcher;

/** No healthy candidates at the local assignment boundary. */
public final class DispatchTargetUnavailableException extends RuntimeException {
    public DispatchTargetUnavailableException() { super("no healthy dispatcher targets available"); }
}
