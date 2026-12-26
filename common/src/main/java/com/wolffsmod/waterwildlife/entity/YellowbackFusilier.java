package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellowback Fusilier, Gelbrücken-Füsilier, Fusilier à dos jaune. */
public class YellowbackFusilier extends WildFish
{
    public YellowbackFusilier(EntityType<? extends YellowbackFusilier> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOWBACK_FUSILIER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellowback_fusilier.";
    }
}
