package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Walking catfish, Froschwels, poisson-chat marcheur. Roots through muddy water after dark. */
public class WalkingCatfish extends WildFish
{
    public WalkingCatfish(EntityType<? extends WalkingCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WALKING_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.walking_catfish.";
    }
}
