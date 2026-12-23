package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** African jewelfish, Juwelenbuntbarsch, cichlidé joyau. */
public class AfricanJewelfish extends WildFish
{
    public AfricanJewelfish(EntityType<? extends AfricanJewelfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AFRICAN_JEWELFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.african_jewelfish.";
    }
}
