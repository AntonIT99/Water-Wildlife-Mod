package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** White seabream, Geißbrasse, sar commun. Bars on its flanks and a black saddle before the tail. */
public class WhiteSeabream extends WildFish
{
    public WhiteSeabream(EntityType<? extends WhiteSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITE_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.white_seabream.";
    }
}
