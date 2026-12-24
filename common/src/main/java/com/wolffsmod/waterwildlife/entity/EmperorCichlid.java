package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Emperor cichlid, Tanganjika-Riesenbuntbarsch, cichlidé empereur. The largest cichlid of Africa. */
public class EmperorCichlid extends WildFish
{
    public EmperorCichlid(EntityType<? extends EmperorCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EMPEROR_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.emperor_cichlid.";
    }
}
