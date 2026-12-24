package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rough-skinned newt, Rauhäutiger Gelbbauchmolch, triton rugueux. Poisonous enough to kill whoever eats it. */
public class RoughSkinnedNewt extends WildFish
{
    public RoughSkinnedNewt(EntityType<? extends RoughSkinnedNewt> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROUGH_SKINNED_NEWT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rough_skinned_newt.";
    }
}
