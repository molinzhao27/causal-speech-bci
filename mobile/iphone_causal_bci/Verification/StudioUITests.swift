// Release smoke tests for the full local T15 validation pack. The test
// target is generated separately by check_studio_ui.sh --val-only.
import XCTest

final class StudioUITests: XCTestCase {
    @MainActor private func capture(_ name: String) {
        let image = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        image.name = name
        image.lifetime = .keepAlways
        add(image)
    }

    @MainActor private func recordState(_ app: XCUIApplication, _ name: String) {
        capture(name)
        let tree = XCTAttachment(string: app.debugDescription)
        tree.name = name + "-accessibility"
        tree.lifetime = .keepAlways
        add(tree)
    }

    @MainActor private func launch() -> XCUIApplication {
        continueAfterFailure = false
        let app = XCUIApplication()
        app.launchArguments = ["--val-only"]
        app.launch()
        XCTAssertTrue(app.buttons["studio.play"].waitForExistence(timeout: 30))
        XCTAssertTrue(app.debugDescription.contains("de1ec049"))
        XCTAssertFalse(app.debugDescription.uppercased().contains("SIRLOIN"))
        return app
    }

    @MainActor private func tap(_ app: XCUIApplication, _ name: String) {
        let button = app.buttons[name].firstMatch
        XCTAssertTrue(button.waitForExistence(timeout: 12), name)
        XCTAssertTrue(button.wait(for: \.isHittable, toEqual: true, timeout: 5), name)
        button.tap()
    }

    @MainActor private func waitForPlayLabel(_ app: XCUIApplication, _ text: String, timeout: Double = 15) {
        let button = app.buttons.matching(NSPredicate(format: "label == %@", text)).firstMatch
        XCTAssertTrue(button.waitForExistence(timeout: timeout), text)
    }

    @MainActor private func search(_ app: XCUIApplication, _ query: String) {
        tap(app, "Browse all 713 validation trials")
        let field = app.searchFields.firstMatch
        XCTAssertTrue(field.waitForExistence(timeout: 10))
        field.tap()
        field.typeText(query)
    }

    @MainActor private func toggle(_ app: XCUIApplication, _ name: String, to value: String) {
        let row = app.switches[name].firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 10), name)
        let control = row.switches.firstMatch
        if control.exists { control.tap() } else { row.tap() }
        XCTAssertEqual(row.value as? String, value)
    }

    @MainActor func testBlindSoloAndUnreleasedEnd() {
        let app = launch()
        for number in [231, 7] {
            search(app, number == 231 ? "val-231" : "7")
            XCTAssertFalse(app.debugDescription.contains("ozone depletion"))
            tap(app, "Solo Trial \(number)")
            XCTAssertFalse(app.buttons["Edit clip 2"].exists)
            if number == 231 {
                tap(app, "Reveal attempted cues")
                XCTAssertTrue(app.debugDescription.contains("ozone depletion"))
                tap(app, "Hide attempted cues")
                tap(app, "Speed 1 times")
            }
            tap(app, "studio.play")
            waitForPlayLabel(app, "Play again", timeout: 130)
            let state = app.debugDescription
            if number == 231 {
                XCTAssertTrue(state.contains("depletion") && state.contains("1 turn released"))
                XCTAssertTrue(state.contains("Released WER"))
                capture("long-turn")
            } else {
                XCTAssertTrue(state.contains("No endpoint") && state.contains("Displayed WER"))
                XCTAssertFalse(state.contains("Releasing "))
                capture("unreleased")
                tap(app, "Replay with 10 seconds of recorded rest")
                waitForPlayLabel(app, "Pause")
                waitForPlayLabel(app, "Play again", timeout: 130)
                XCTAssertTrue(app.debugDescription.contains("1 turn released"))
                XCTAssertFalse(app.buttons["Replay with 10 seconds of recorded rest"].exists)
                capture("with-rest")
            }
            tap(app, "Back to composer")
            if number == 7 { XCTAssertTrue(app.buttons["Edit clip 2"].waitForExistence(timeout: 6)) }
        }
    }

    @MainActor func testDateFilterAndRandomSolo() {
        let app = launch()
        tap(app, "Browse all 713 validation trials")
        tap(app, "2023.08.13")
        XCTAssertTrue(app.buttons["Solo Trial 46"].waitForExistence(timeout: 6))
        XCTAssertFalse(app.buttons["Solo Trial 0"].exists)
        tap(app, "2023.08.13")
        XCTAssertTrue(app.buttons["Solo Trial 0"].waitForExistence(timeout: 6))
        tap(app, "2023.08.13")
        tap(app, "Random solo trial")
        XCTAssertTrue(app.buttons["Edit clip 1"].waitForExistence(timeout: 6))
        XCTAssertFalse(app.buttons["Edit clip 2"].exists)
        XCTAssertTrue(app.debugDescription.contains("2023.08.13"))
    }

    @MainActor func testEditingStepAndReset() {
        let app = launch()
        tap(app, "Attempted vs Passive Listening Proof")
        tap(app, "Edit clip 1")
        tap(app, "Insert before")
        search(app, "val-231")
        tap(app, "Add Trial 231")
        tap(app, "Edit clip 1")
        tap(app, "Pause inside speech")
        tap(app, "Insert thinking pause")
        XCTAssertTrue(app.buttons["Edit clip 6"].waitForExistence(timeout: 6))
        tap(app, "Edit clip 1")
        tap(app, "Duplicate")
        XCTAssertTrue(app.buttons["Edit clip 7"].waitForExistence(timeout: 6))
        tap(app, "Edit clip 2")
        tap(app, "Delete")
        XCTAssertTrue(app.buttons["Edit clip 7"].waitForNonExistence(timeout: 6))
        tap(app, "studio.play")
        waitForPlayLabel(app, "Pause")
        tap(app, "Speed 1 times")
        tap(app, "studio.play")
        tap(app, "Step one neural chunk")
        waitForPlayLabel(app, "Resume")
        tap(app, "Studio settings and benchmarks")
        let beam = app.buttons["Beam-3"].firstMatch
        XCTAssertTrue(beam.waitForExistence(timeout: 8))
        XCTAssertFalse(beam.isEnabled)
        XCTAssertFalse(app.switches["Long pause hold"].firstMatch.isEnabled)
        tap(app, "Done")
        tap(app, "studio.play")
        tap(app, "Back to composer")
        tap(app, "Clear timeline")
        let clear = app.sheets.buttons["Clear timeline"].firstMatch
        XCTAssertTrue(clear.waitForExistence(timeout: 6))
        clear.tap()
        XCTAssertTrue(app.staticTexts["No clips in timeline"].waitForExistence(timeout: 6))
        XCTAssertFalse(app.buttons["studio.play"].isEnabled)
        XCTAssertFalse(app.buttons["Step one neural chunk"].isEnabled)
        tap(app, "Generate random conversation")
        XCTAssertTrue(app.buttons["Edit clip 3"].waitForExistence(timeout: 6))
        XCTAssertTrue(app.buttons["studio.play"].isEnabled)
    }

    @MainActor func testResumeAndSettings() {
        let app = launch()
        tap(app, "Attempted vs Passive Listening Proof")
        tap(app, "Step one neural chunk")
        waitForPlayLabel(app, "Resume")
        tap(app, "studio.play")
        waitForPlayLabel(app, "Pause")
        XCUIDevice.shared.press(.home)
        app.activate()
        waitForPlayLabel(app, "Resume")
        tap(app, "studio.play")
        tap(app, "Replay diagnostics")
        tap(app, "Done")
        waitForPlayLabel(app, "Resume")
        tap(app, "Back to composer")
        tap(app, "Studio settings and benchmarks")
        tap(app, "Beam-3")
        toggle(app, "Calibrated gate · 0.00133", to: "1")
        toggle(app, "Long pause hold", to: "0")
        tap(app, "Done")
        tap(app, "Step one neural chunk")
        waitForPlayLabel(app, "Resume")
        XCTAssertTrue(app.debugDescription.contains("Beam-3 · Calibrated 0.00133"))
        tap(app, "Replay diagnostics")
        XCTAssertTrue(app.debugDescription.contains("0.001328945"))
        let list = app.collectionViews.firstMatch
        XCTAssertTrue(list.waitForExistence(timeout: 6))
        // Read-only labels in a List row need no tap target. Verify both
        // actual label frames are on screen, including the lower one.
        let thermal = list.staticTexts.matching(NSPredicate(format: "label CONTAINS 'Thermal state'")).firstMatch
        let footprint = list.staticTexts.matching(NSPredicate(format: "label CONTAINS 'App footprint'")).firstMatch
        func visible(_ element: XCUIElement) -> Bool {
            guard element.exists else { return false }
            let rect = element.frame
            return !rect.isEmpty && app.frame.intersection(list.frame).contains(rect)
        }
        for _ in 0..<6 where !visible(thermal) || !visible(footprint) { list.swipeUp() }
        recordState(app, "conditions")
        XCTAssertTrue(visible(thermal), "Thermal state in diagnostics")
        XCTAssertTrue(visible(footprint), "App footprint in diagnostics")
        XCTAssertTrue(app.debugDescription.contains(" MB"))
    }

    @MainActor func testBackgroundStopsBenchmarkAndStudioCanResume() {
        let app = launch()
        tap(app, "Studio settings and benchmarks")
        tap(app, "Causal-v2d validation")
        toggle(app, "Real-time paced (320 ms)", to: "1")
        let state = app.debugDescription
        XCTAssertTrue(state.contains("Metal 3 (GPU)") && state.contains("12 trials"))
        XCTAssertFalse(state.uppercased().contains("SIRLOIN"))
        tap(app, "Run validation")
        XCTAssertTrue(app.buttons["Stop replay"].firstMatch.waitForExistence(timeout: 15))
        XCUIDevice.shared.press(.home)
        app.activate()
        XCTAssertTrue(app.staticTexts["Replay stopped"].firstMatch.waitForExistence(timeout: 15))
        tap(app, "Done")
        tap(app, "Step one neural chunk")
        waitForPlayLabel(app, "Resume")
    }

    @MainActor func testLegacyPlaybackStopsWhenInactive() {
        let app = launch()
        tap(app, "Studio settings and benchmarks")
        tap(app, "Legacy Core ML baseline (Whisper-Base)")
        tap(app, "Play selected trial")
        XCTAssertTrue(app.buttons["Stop playback"].firstMatch.waitForExistence(timeout: 12))
        XCUIDevice.shared.press(.home)
        app.activate()
        XCTAssertTrue(app.buttons["Play selected trial"].firstMatch.waitForExistence(timeout: 5))
        XCTAssertFalse(app.alerts.firstMatch.exists)
        tap(app, "Benchmark")
        tap(app, "Run Live Benchmark")
        XCTAssertTrue(app.buttons["Stop run"].firstMatch.waitForExistence(timeout: 15))
        XCUIDevice.shared.press(.home)
        app.activate()
        XCTAssertTrue(app.staticTexts["Run stopped."].firstMatch.waitForExistence(timeout: 20))
        // The presenting legacy sheet has its own Done button underneath.
        let bar = app.navigationBars["Benchmarks"]
        let done = bar.buttons["Done"].firstMatch
        recordState(app, "legacy-cancelled")
        XCTAssertTrue(done.waitForExistence(timeout: 10))
        XCTAssertTrue(done.wait(for: \.isHittable, toEqual: true, timeout: 8))
        done.tap()
        XCTAssertTrue(bar.waitForNonExistence(timeout: 10))
        tap(app, "Done")
        XCTAssertTrue(app.buttons["studio.play"].waitForExistence(timeout: 12))
    }

    @MainActor func testRotateDuringReplay() {
        let app = launch()
        defer { XCUIDevice.shared.orientation = .portrait }
        tap(app, "Attempted vs Passive Listening Proof")
        tap(app, "Speed 1 times")
        tap(app, "studio.play")
        waitForPlayLabel(app, "Pause")
        XCUIDevice.shared.orientation = .landscapeLeft
        waitForPlayLabel(app, "Play again", timeout: 60)
        tap(app, "Reveal attempted cues")
        let turn = app.descendants(matching: .any)
            .matching(NSPredicate(format: "label CONTAINS 'Released ·'")).firstMatch
        XCTAssertTrue(turn.waitForExistence(timeout: 8) && turn.isHittable)
        XCTAssertTrue(app.debugDescription.contains("1 turn released"))
        capture("rotated-turn")
        tap(app, "Back to composer")
        XCTAssertTrue(app.buttons["Edit clip 1"].firstMatch.isHittable)
        XCTAssertTrue(app.buttons["Browse all 713 validation trials"].firstMatch.isHittable)
        capture("rotated-composer")
    }

    @MainActor func testLastTurnStaysVisible() {
        let app = launch()
        tap(app, "Attempted vs Passive Listening Proof")
        for _ in 0..<6 {
            tap(app, "Edit clip 1")
            tap(app, "Duplicate")
        }
        tap(app, "Speed 1 times")
        tap(app, "studio.play")
        waitForPlayLabel(app, "Play again", timeout: 90)
        tap(app, "Reveal attempted cues")
        let released = app.descendants(matching: .any)
            .matching(NSPredicate(format: "label CONTAINS 'Released ·'")).firstMatch
        XCTAssertTrue(released.waitForExistence(timeout: 8))
        XCTAssertTrue(released.isHittable)
        XCTAssertTrue(app.debugDescription.contains("1 turn released"))
        capture("scroll")
    }
}
