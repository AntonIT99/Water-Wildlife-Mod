package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tiger pufferfish, Tigerfugu, fugu tigre. The most prized fugu, and deadly if cut wrongly. */
public class TigerPufferfish extends WildFish
{
    public TigerPufferfish(EntityType<? extends TigerPufferfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TIGER_PUFFERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tiger_pufferfish.";
    }
}
