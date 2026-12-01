// AnyaTennisApp.kt -- record a tennis match; get the highlight reel seconds after Stop.
package com.build2launch.anyatennis.app

import android.app.Application
import com.build2launch.anyatennis.storage.MatchStore

class AnyaTennisApp : Application() {
    override fun onCreate() {
        super.onCreate()
        MatchStore.init(this)
        model = AppModel(this)
        model.launch()
    }

    companion object {
        lateinit var model: AppModel
            private set
    }
}
