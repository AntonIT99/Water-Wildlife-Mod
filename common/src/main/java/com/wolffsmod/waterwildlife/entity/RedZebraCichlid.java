package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red zebra cichlid, Roter Zebrabuntbarsch, zébré rouge. Its females are orange, its males pale blue. */
public class RedZebraCichlid extends WildFish
{
    public RedZebraCichlid(EntityType<? extends RedZebraCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_ZEBRA_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_zebra_cichlid.";
    }
}
