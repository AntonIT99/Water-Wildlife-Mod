package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Oceanic whitetip shark, Weißspitzen-Hochseehai, requin longimane. Roams the warm open ocean, often with pilot fish. */
public class OceanicWhitetipShark extends WildFish
{
    public OceanicWhitetipShark(EntityType<? extends OceanicWhitetipShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OCEANIC_WHITETIP_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.oceanic_whitetip_shark.";
    }
}
