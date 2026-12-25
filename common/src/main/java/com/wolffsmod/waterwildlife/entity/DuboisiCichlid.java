package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Duboisi cichlid, Weißpunkt-Brabantbuntbarsch, duboisi. Grazes algae off the rocks of Lake Tanganyika. */
public class DuboisiCichlid extends WildFish
{
    public DuboisiCichlid(EntityType<? extends DuboisiCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DUBOISI_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.duboisi_cichlid.";
    }
}
