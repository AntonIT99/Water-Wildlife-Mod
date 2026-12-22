package com.wolffsmod.waterwildlife.dev;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.world.VanillaFish;
import dev.testbridge.api.TestBridge;

import net.minecraft.client.Minecraft;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.entity.Entity;

import java.util.Map;
import java.util.TreeMap;

/**
 * What this mod reports to the Test Bridge. The only class that mentions the bridge, so it may be
 * loaded only after checking that the bridge is present.
 */
public final class BridgeHooks
{
    private BridgeHooks()
    {}

    public static void register()
    {
        TestBridge.registerStateSource(WaterWildlife.MOD_ID, state ->
        {
            state.put("disableVanillaFish", WildlifeConfig.disableVanillaFish());
            state.object("creatures", creatures -> count().forEach((type, amount) -> creatures.put(type, (long) amount)));
        });
    }

    /** This mod's creatures and vanilla's fish that the client currently knows of, by type. */
    private static Map<String, Integer> count()
    {
        Map<String, Integer> counts = new TreeMap<>();
        if (Minecraft.getInstance().level == null)
            return counts;
        for (Entity entity : Minecraft.getInstance().level.entitiesForRendering())
        {
            var id = BuiltInRegistries.ENTITY_TYPE.getKey(entity.getType());
            if (id.getNamespace().equals(WaterWildlife.MOD_ID) || VanillaFish.types().contains(entity.getType()))
                counts.merge(id.toString(), 1, Integer::sum);
        }
        return counts;
    }
}
