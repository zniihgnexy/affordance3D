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
        case .summary: return "点抽屉：查看历史"
        case .history: return "再点：透视"
        case .historyAndSeeThrough: return "再点：收起"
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
        case .findMarkers: return "对准柜子，让标记 A 和 B 都出现在画面里"
        case .recordClosed: return "关好抽屉，按「记录：关」，拿稳半秒"
        case .recordOpen: return "拉开抽屉，按「记录：开」，拿稳半秒"
        case .takeSnapshot: return "抽屉开着，从上往下对准里面，按「拍下内部」"
        case .save: return "关上抽屉，按「保存」"
        case .done: return "已保存。返回首页，之后进入「回来」"
        }
    }

    /// Title of the main button; nil when there is nothing to press.
    public var buttonTitle: String? {
        switch self {
        case .findMarkers, .done: return nil
        case .recordClosed: return "记录：关"
        case .recordOpen: return "记录：开"
        case .takeSnapshot: return "拍下内部"
        case .save: return "保存"
        }
    }
}
