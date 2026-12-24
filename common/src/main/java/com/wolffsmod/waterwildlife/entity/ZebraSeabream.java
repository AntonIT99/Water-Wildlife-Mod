package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Zebra seabream, Zebrabrasse, sar tambour. Five broad dark bars and thick lips. */
public class ZebraSeabream extends WildFish
{
    public ZebraSeabream(EntityType<? extends ZebraSeabream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ZEBRA_SEABREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.zebra_seabream.";
    }
}
