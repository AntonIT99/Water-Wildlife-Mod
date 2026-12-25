package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Smooth hammerhead, Glatter Hammerhai, requin-marteau commun. The hammerhead of temperate seas, without a notch in the middle of its head. */
public class SmoothHammerhead extends WildFish
{
    public SmoothHammerhead(EntityType<? extends SmoothHammerhead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SMOOTH_HAMMERHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.smooth_hammerhead.";
    }
}
