package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Zebra mbuna, Blauer Malawibuntbarsch, mbuna zébré. Large groups of it graze the rocks of Lake Malawi. */
public class ZebraMbuna extends WildFish
{
    public ZebraMbuna(EntityType<? extends ZebraMbuna> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ZEBRA_MBUNA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.zebra_mbuna.";
    }
}
