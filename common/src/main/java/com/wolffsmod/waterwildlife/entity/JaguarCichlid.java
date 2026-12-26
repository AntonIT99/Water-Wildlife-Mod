package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Jaguar Cichlid, Managua-Buntbarsch, Cichlidé jaguar. */
public class JaguarCichlid extends WildFish
{
    public JaguarCichlid(EntityType<? extends JaguarCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JAGUAR_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.jaguar_cichlid.";
    }
}
