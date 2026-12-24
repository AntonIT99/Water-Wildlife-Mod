package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Live sharksucker, Gestreifter Schiffshalter, rémora fuselé. Rides below sharks, rays, turtles and whales. */
public class LiveSharksucker extends WildFish
{
    public LiveSharksucker(EntityType<? extends LiveSharksucker> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LIVE_SHARKSUCKER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.live_sharksucker.";
    }
}
