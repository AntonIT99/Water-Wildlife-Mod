package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Starry smooth-hound, Weißgefleckter Glatthai, émissole tachetée. A slender grey shark with white stars that cracks crabs. */
public class StarrySmoothHound extends WildFish
{
    public StarrySmoothHound(EntityType<? extends StarrySmoothHound> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.STARRY_SMOOTH_HOUND;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.starry_smooth_hound.";
    }
}
