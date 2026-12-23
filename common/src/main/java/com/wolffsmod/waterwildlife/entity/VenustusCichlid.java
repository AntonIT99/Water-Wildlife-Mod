package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Venustus or giraffe cichlid, Pfauenmaulbrüter, cichlidé girafe. Lies half buried in the sand until a small fish comes near. */
public class VenustusCichlid extends WildFish
{
    public VenustusCichlid(EntityType<? extends VenustusCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.VENUSTUS_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.venustus_cichlid.";
    }
}
