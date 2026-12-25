package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rock gunnel or butterfish, Butterfisch, gonelle. A slippery ribbon with a row of ringed spots; waits for the tide under stones. */
public class RockGunnel extends WildFish
{
    public RockGunnel(EntityType<? extends RockGunnel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROCK_GUNNEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rock_gunnel.";
    }
}
