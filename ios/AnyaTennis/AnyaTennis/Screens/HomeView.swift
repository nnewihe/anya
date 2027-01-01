// HomeView.swift
//
// The first screen: "Hi, Sam" when signed in, the app's tagline, centred, and the two ways in,
// "Start a match" and "My matches"; the gear opens Settings, the person icon the
// account, and a line under the buttons says what the plan allows ("1 free match available").
import SwiftUI

struct HomeView: View {
    @EnvironmentObject private var model: AppModel
    @EnvironmentObject private var auth: AuthService
    @EnvironmentObject private var entitlements: EntitlementService

    private var finished: [MatchManifest] { model.matches.filter { $0.state == .finished } }
    private var unfinished: [MatchManifest] {
        model.matches.filter { [.calibrated, .paused, .recording, .needsCourt, .failed, .finishing, .awaitingPremium].contains($0.state) }
    }

    var body: some View {
        GeometryReader { geo in
            ScrollView {
                VStack(alignment: .leading, spacing: 28) {
                    topBar
                    Spacer(minLength: 0)
                    hero
                    if !unfinished.isEmpty { interruptedBanner }
                    Spacer(minLength: 0)
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 16)
                .frame(minHeight: geo.size.height)
            }
        }
        .scrollIndicators(.hidden)
        .background(Theme.background.ignoresSafeArea())
        .onAppear { model.refresh() }
    }

    // ── top ───────────────────────────────────────────────────────────────

    private var topBar: some View {
        HStack {
            VStack(alignment: .leading, spacing: 6) {
                if let user = auth.user {
                    Text(AccountNames.greeting(name: user.name, email: user.email))
                        .font(.title3.weight(.semibold)).lineLimit(1)
                }
                Wordmark()
            }
            Spacer()
            Button { model.showMatches() } label: {
                Label(finished.isEmpty ? "My matches" : "My matches · \(finished.count)", systemImage: "film.stack")
            }
            .buttonStyle(.secondary)
            CircleIconButton(systemImage: "gearshape") { model.showSettings() }
                .accessibilityLabel("Settings")
            CircleIconButton(systemImage: "person.crop.circle") {
                model.sheet = auth.isSignedIn ? .account : .signIn
            }
            .accessibilityLabel(auth.isSignedIn ? "Account" : "Sign in")
        }
    }

    private var hero: some View {
        VStack(alignment: .center, spacing: 16) {
            Text("CUT THE DEAD TIME. SEE THE ACTION.")
                .font(.caption.weight(.bold)).tracking(1.6).foregroundColor(Theme.accent)
            (Text("Watch your match in minutes, ") + Text("not hours.").foregroundColor(Theme.accent))
                .font(Theme.display(38, .heavy))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 12) {
                Button { Task { await model.newMatch() } } label: {
                    Label("Start a match", systemImage: "record.circle")
                }
                .buttonStyle(.primary(Theme.accent, large: true))
                Button { model.showMatches() } label: { Text("My matches") }
                    .buttonStyle(.secondary)
            }
            .padding(.top, 4)
            planLine
        }
        .frame(maxWidth: .infinity)
    }

    /// "1 free match available", "Next free match Feb 3", "Premium · …".
    @ViewBuilder private var planLine: some View {
        let line = entitlements.statusLine
        if !line.isEmpty {
            Button {
                if !auth.isSignedIn { model.sheet = .signIn }
                else if entitlements.isPremium { model.sheet = .account }
                else { model.sheet = .paywall(nil) }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: entitlements.isPremium ? "checkmark.seal.fill" : "film")
                    Text(line)
                    if auth.isSignedIn && !entitlements.isPremium && entitlements.info?.freeMatchAvailable == false {
                        Text("· Go Premium").foregroundStyle(Theme.accent)
                    }
                }
                .font(.footnote.weight(.medium)).foregroundStyle(.secondary)
            }
            .buttonStyle(.plain)
        }
    }

    private var waitingForCourt: Int { unfinished.filter { $0.state == .needsCourt }.count }
    private var waitingForPremium: Int { unfinished.filter { $0.state == .awaitingPremium }.count }

    private var bannerTitle: String {
        if waitingForPremium == unfinished.count {
            return waitingForPremium == 1 ? "A match is waiting for its reel" : "\(waitingForPremium) matches are waiting for their reels"
        }
        if waitingForCourt == unfinished.count {
            return waitingForCourt == 1 ? "A match is waiting for its court" : "\(waitingForCourt) matches are waiting for their court"
        }
        return unfinished.count == 1 ? "A match was interrupted" : "\(unfinished.count) matches need finishing"
    }

    private var bannerText: String {
        if waitingForPremium == unfinished.count { return "It's saved. Make the reel from My matches." }
        return waitingForCourt == unfinished.count ? "Tap the four corners in My matches to make the reel."
                                            : "What was recorded is safe. Pick it up in My matches."
    }

    private var interruptedBanner: some View {
        Button { model.showMatches() } label: {
            HStack(spacing: 14) {
                Image(systemName: "pause.circle.fill").font(.title2).foregroundStyle(Theme.warning)
                VStack(alignment: .leading, spacing: 2) {
                    Text(bannerTitle).font(.headline)
                    Text(bannerText).font(.subheadline).foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "chevron.right").foregroundStyle(.tertiary)
            }
            .card(padding: 16, fill: Theme.warning.opacity(0.12))
        }
        .buttonStyle(.plain)
    }
}
