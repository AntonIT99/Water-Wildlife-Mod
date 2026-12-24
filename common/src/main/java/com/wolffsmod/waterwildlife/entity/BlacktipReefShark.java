package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blacktip reef shark, Schwarzspitzen-Riffhai, requin à pointes noires. The shark of the shallows, and a shy one. */
public class BlacktipReefShark extends WildFish
{
    public BlacktipReefShark(EntityType<? extends BlacktipReefShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACKTIP_REEF_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blacktip_reef_shark.";
    }
}
