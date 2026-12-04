import Foundation

public enum EventSource: String, Codable, Equatable {
    /// Written by a button in the first visit.
    case recorded
    /// Seen by the app in the second visit.
    case observed
}

/// One line of the drawer's state history (memory.json `events`).
public struct DrawerEvent: Codable, Equatable {
    public let at: Date
    public let isOpen: Bool
    /// Opening in centimetres, to 0.1 cm.
    public let openingCm: Double
    public let source: EventSource
    /// The change happened while nobody was looking (between the two visits).
    public let whileAway: Bool
    /// Short English note for the history card: "recorded", "axis set", "changed while away", "observed".
    public let note: String

    enum CodingKeys: String, CodingKey {
        case at, source, note
        case isOpen = "is_open"
        case openingCm = "opening_cm"
        case whileAway = "while_away"
    }

    public init(at: Date, opening: Double, source: EventSource, whileAway: Bool = false, note: String) {
        self.at = at
        self.isOpen = !SlideFit.isClosed(opening)
        self.openingCm = (max(0, opening) * 1000).rounded() / 10
        self.source = source
        self.whileAway = whileAway
        self.note = note
    }

    public var opening: Double { openingCm / 100 }
}

/// Second visit: turns the live (smoothed) opening into history events.
///
/// - Arrival: once the opening has been steady for `settleSeconds`, it is compared with the last event; a
///   difference above 2 cm is written as "changed while away".
/// - After that, every steady opening that differs from the last event by more than 2 cm is written as "observed".
/// Steady means within `settleTolerance` of where it was `settleSeconds` ago, so pushing the drawer does not
/// write a line per frame. Value type: `observing` returns a new tracker.
public struct EventTracker: Equatable {
    public static let settleSeconds: TimeInterval = 1
    public static let settleTolerance = 0.01

    public let events: [DrawerEvent]
    public let arrivalChecked: Bool
    let candidate: Double?
    let candidateSince: Date?

    public init(events: [DrawerEvent]) {
        self.init(events: events, arrivalChecked: false, candidate: nil, candidateSince: nil)
    }

    init(events: [DrawerEvent], arrivalChecked: Bool, candidate: Double?, candidateSince: Date?) {
        self.events = events
        self.arrivalChecked = arrivalChecked
        self.candidate = candidate
        self.candidateSince = candidateSince
    }

    public func observing(opening: Double, at time: Date) -> EventTracker {
        guard let candidate, let since = candidateSince, abs(opening - candidate) <= Self.settleTolerance else {
            return EventTracker(events: events, arrivalChecked: arrivalChecked, candidate: opening, candidateSince: time)
        }
        guard time.timeIntervalSince(since) >= Self.settleSeconds else { return self }
        let changed = events.last.map { SlideFit.hasChanged(remembered: $0.opening, current: opening) } ?? false
        guard changed else {
            return EventTracker(events: events, arrivalChecked: true, candidate: candidate, candidateSince: since)
        }
        let event = arrivalChecked
            ? DrawerEvent(at: time, opening: opening, source: .observed, note: "observed")
            : DrawerEvent(at: time, opening: opening, source: .observed, whileAway: true, note: "changed while away")
        return EventTracker(events: events + [event], arrivalChecked: true, candidate: candidate, candidateSince: since)
    }
}

public struct HistoryRow: Equatable {
    public let time: String
    public let state: String
    public let note: String
    /// Orange in the card: the change that happened while away.
    public let isHighlighted: Bool
}

/// The "Drawer history" card: the latest events, newest at the bottom, and a last line for now.
public enum HistoryCard {
    public static let title = "Drawer history"
    public static let maximumRows = 6
    public static let seeThroughFooter = "See-through: on (shows when closed)"

    public static func rows(events: [DrawerEvent], currentOpening: Double, now: Date,
                            timeZone: TimeZone = .current) -> [HistoryRow] {
        let past = events.suffix(maximumRows - 1).map { event in
            HistoryRow(time: DrawerText.clock(event.at, timeZone: timeZone), state: DrawerText.stateWord(event.opening),
                       note: event.note, isHighlighted: event.whileAway)
        }
        let current = HistoryRow(time: DrawerText.clock(now, timeZone: timeZone),
                                 state: DrawerText.stateWord(currentOpening), note: "now", isHighlighted: false)
        return past + [current]
    }
}
