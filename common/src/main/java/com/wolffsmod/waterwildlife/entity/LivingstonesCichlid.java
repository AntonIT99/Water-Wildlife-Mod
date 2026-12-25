package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Livingstone's cichlid, Schläfer, cichlidé de Livingston. Known for playing dead to lure small fish. */
public class LivingstonesCichlid extends WildFish
{
    public LivingstonesCichlid(EntityType<? extends LivingstonesCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LIVINGSTONES_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.livingstones_cichlid.";
    }
}
