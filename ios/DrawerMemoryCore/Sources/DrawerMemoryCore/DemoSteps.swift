/// Second visit: each tap on the drawer moves to the next stage, and the third tap goes back to the first.
public enum RevisitStage: Int, CaseIterable, Equatable {
    /// Box, arrow and the state label.
    case summary
    /// Plus the history card.
    case history
    /// Plus see-through, drawn only while the drawer is closed.
    case historyAndSeeThrough

    public var next: RevisitStage { RevisitStage(rawValue: (rawValue + 1) % Self.allCases.count) ?? .summary }

    public var showsHistory: Bool { self != .summary }

    public var isSeeThroughOn: Bool { self == .historyAndSeeThrough }

    public func showsSeeThrough(opening: Double) -> Bool { isSeeThroughOn && SlideFit.isClosed(opening) }

    /// Card footer while see-through is on but the drawer is open.
    public func historyFooter(opening: Double) -> String? {
        isSeeThroughOn && !SlideFit.isClosed(opening) ? HistoryCard.seeThroughFooter : nil
    }

    /// The one-line hint at the bottom of the screen.
    public var hint: String {
        switch self {
        case .summary: return "Tap the drawer: history"
        case .history: return "Tap again: see-through"
        case .historyAndSeeThrough: return "Tap again: hide"
        }
    }
}

/// First visit, one step at a time: the hint says what to do and the single main button does it.
public enum RememberStep: Equatable {
    case findMarkers
    case recordClosed
    case recordOpen
    case takeSnapshot
    case save
    case done

    public static func current(markersSeen: Bool, hasClosed: Bool, hasAxis: Bool, hasSnapshot: Bool,
                               saved: Bool) -> RememberStep {
        if saved { return .done }
        if !markersSeen && !hasClosed { return .findMarkers }
        if !hasClosed { return .recordClosed }
        if !hasAxis { return .recordOpen }
        if !hasSnapshot { return .takeSnapshot }
        return .save
    }

    public var hint: String {
        switch self {
        case .findMarkers: return "Point at the cabinet so that markers A and B are both in view"
        case .recordClosed: return "Close the drawer, press \"Record: closed\" and hold steady for half a second"
        case .recordOpen: return "Open the drawer, press \"Record: open\" and hold steady for half a second"
        case .takeSnapshot: return "With the drawer open, point down into it and press \"Photograph inside\""
        case .save: return "Close the drawer and press \"Save\""
        case .done: return "Saved. Go back to the home screen; next time choose \"Visit 2: Come back\""
        }
    }

    /// Title of the main button; nil when there is nothing to press.
    public var buttonTitle: String? {
        switch self {
        case .findMarkers, .done: return nil
        case .recordClosed: return "Record: closed"
        case .recordOpen: return "Record: open"
        case .takeSnapshot: return "Photograph inside"
        case .save: return "Save"
        }
    }
}
