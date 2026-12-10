import Foundation
import Testing
@testable import DrawerMemoryCore

@Suite("History events, the tap cycle, first-visit steps")
struct EventsAndStepsTests {
    /// Feeds the tracker one opening per frame (30 frames a second) for `seconds`.
    static func feed(_ tracker: EventTracker, opening: Double, from start: Date, seconds: Double) -> EventTracker {
        stride(from: 0.0, through: seconds, by: 1.0 / 30).reduce(tracker) {
            $0.observing(opening: opening, at: start.addingTimeInterval($1))
        }
    }

    @Test("tapping cycles summary → history → history with see-through → summary")
    func tapCycle() {
        #expect(RevisitStage.summary.next == .history)
        #expect(RevisitStage.history.next == .historyAndSeeThrough)
        #expect(RevisitStage.historyAndSeeThrough.next == .summary)
        #expect(!RevisitStage.summary.showsHistory && RevisitStage.history.showsHistory)
        #expect(RevisitStage.allCases.map(\.hint) == ["Tap the drawer: history", "Tap again: see-through", "Tap again: hide"])
    }

    @Test("see-through only in the third stage and only while closed",
          arguments: [(RevisitStage.summary, 0.0, false), (.history, 0.0, false),
                      (.historyAndSeeThrough, 0.0, true), (.historyAndSeeThrough, 0.2, false)])
    func seeThroughRule(stage: RevisitStage, opening: Double, shown: Bool) {
        #expect(stage.showsSeeThrough(opening: opening) == shown)
    }

    @Test("the card says see-through waits for the drawer to close")
    func footer() {
        #expect(RevisitStage.historyAndSeeThrough.historyFooter(opening: 0.2) == HistoryCard.seeThroughFooter)
        #expect(RevisitStage.historyAndSeeThrough.historyFooter(opening: 0) == nil)
        #expect(RevisitStage.history.historyFooter(opening: 0.2) == nil)
    }

    @Test("arrival: a drawer opened while away is written once, marked while away")
    func arrivalWhileAway() throws {
        let start = Fixture.clock(14, 30)
        let tracker = Self.feed(EventTracker(events: Fixture.firstVisitEvents()), opening: 0.20, from: start,
                                seconds: 3)
        #expect(tracker.events.count == 4)
        let event = try #require(tracker.events.last)
        #expect(event.whileAway && event.source == .observed && event.note == "changed while away")
        #expect(event.openingCm == 20)
        #expect(event.at.timeIntervalSince(start) >= EventTracker.settleSeconds)
    }

    @Test("arrival: an unchanged drawer writes nothing, a later change is a plain observation")
    func arrivalUnchangedThenObserved() throws {
        let start = Fixture.clock(14, 30)
        var tracker = Self.feed(EventTracker(events: Fixture.firstVisitEvents()), opening: 0.004, from: start,
                                seconds: 2)
        #expect(tracker.events.count == 3 && tracker.arrivalChecked)
        tracker = Self.feed(tracker, opening: 0.15, from: start.addingTimeInterval(5), seconds: 2)
        let event = try #require(tracker.events.last)
        #expect(tracker.events.count == 4 && !event.whileAway && event.note == "observed")
    }

    @Test("pushing the drawer does not write a line per frame; only the resting place counts")
    func debounce() {
        let start = Fixture.clock(14, 30)
        var tracker = Self.feed(EventTracker(events: Fixture.firstVisitEvents()), opening: 0.20, from: start,
                                seconds: 2)
        #expect(tracker.events.count == 4)
        // Push from 20 cm to 0 over two seconds (never steady), then rest closed.
        let pushStart = start.addingTimeInterval(3)
        for frame in 0..<60 {
            let t = Double(frame) / 30
            tracker = tracker.observing(opening: 0.20 * (1 - t / 2), at: pushStart.addingTimeInterval(t))
        }
        #expect(tracker.events.count == 4)
        tracker = Self.feed(tracker, opening: 0.0, from: pushStart.addingTimeInterval(2), seconds: 2)
        #expect(tracker.events.count == 5)
        #expect(tracker.events.last?.isOpen == false)
        // Jitter within a centimetre at rest writes nothing more.
        tracker = Self.feed(tracker, opening: 0.006, from: pushStart.addingTimeInterval(5), seconds: 2)
        #expect(tracker.events.count == 5)
    }

    @Test("history card: at most 6 lines, newest at the bottom, last line is now")
    func historyCard() {
        let start = Fixture.clock(14, 30)
        var events = Fixture.firstVisitEvents()
        events.append(DrawerEvent(at: start, opening: 0.20, source: .observed, whileAway: true,
                                  note: "changed while away"))
        let rows = HistoryCard.rows(events: events, currentOpening: 0.001, now: Fixture.clock(14, 31),
                                    timeZone: Fixture.utc)
        #expect(rows.count == 5)
        #expect(rows.map(\.time) == ["09:01", "09:01", "09:02", "14:30", "14:31"])
        #expect(rows.map(\.state) == ["closed", "opened 31 cm", "closed", "opened 20 cm", "closed"])
        #expect(rows.map(\.note) == ["recorded", "axis set", "recorded", "changed while away", "now"])
        #expect(rows.map(\.isHighlighted) == [false, false, false, true, false])
        let many = events + events
        let capped = HistoryCard.rows(events: many, currentOpening: 0.2, now: start, timeZone: Fixture.utc)
        #expect(capped.count == HistoryCard.maximumRows)
        #expect(capped.last?.note == "now")
        #expect(capped[capped.count - 2].note == "changed while away")
    }

    @Test("events survive memory.json with the issue's field names")
    func eventsInJSON() throws {
        let data = try MemoryCodec.encode(Fixture.memory())
        let text = try #require(String(data: data, encoding: .utf8))
        #expect(text.contains("\"while_away\"") && text.contains("\"opening_cm\"") && text.contains("\"recorded\""))
        #expect(try MemoryCodec.decode(data).events == Fixture.firstVisitEvents())
    }

    @Test("first visit goes step by step")
    func rememberSteps() {
        typealias S = RememberStep
        #expect(S.current(markersSeen: false, hasClosed: false, hasAxis: false, hasSnapshot: false, saved: false)
                == .findMarkers)
        #expect(S.current(markersSeen: true, hasClosed: false, hasAxis: false, hasSnapshot: false, saved: false)
                == .recordClosed)
        #expect(S.current(markersSeen: false, hasClosed: true, hasAxis: false, hasSnapshot: false, saved: false)
                == .recordOpen)
        #expect(S.current(markersSeen: true, hasClosed: true, hasAxis: true, hasSnapshot: false, saved: false)
                == .takeSnapshot)
        #expect(S.current(markersSeen: true, hasClosed: true, hasAxis: true, hasSnapshot: true, saved: false)
                == .save)
        #expect(S.current(markersSeen: true, hasClosed: true, hasAxis: true, hasSnapshot: true, saved: true)
                == .done)
        #expect(S.findMarkers.buttonTitle == nil && S.recordClosed.buttonTitle == "Record: closed")
    }
}
